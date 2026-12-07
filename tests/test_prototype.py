"""The port in sim/ reproduces legacy/la_sim.py exactly."""
import json
import pathlib
import sys

import pytest

from sim.link import run

LEGACY = pathlib.Path(__file__).resolve().parent.parent / "legacy"
sys.path.insert(0, str(LEGACY))
import la_sim  # noqa: E402

SHORT = dict(slots=6_000, warmup=500, tau_c_ms=20.0)


def legacy_run(**kw):
    """legacy/la_sim.run with its result keys mapped to the port's names."""
    r = la_sim.run(**kw)
    return {"throughput": r["vazao"], "bler": r["bler"], "n": r["n"]}


@pytest.mark.parametrize("policy", ["genie", "fixed", "blind", "shrink", "olla"])
@pytest.mark.parametrize("delay", [0, 1, 26, 542])
@pytest.mark.parametrize("report_period", [1, 10])
def test_port_identical(policy, delay, report_period):
    kw = dict(policy=policy, delay=delay, report_period=report_period,
              margin_db=2.0, step_up=0.2, seed=7, **SHORT)
    assert run(**kw) == legacy_run(**kw)


@pytest.mark.slow
@pytest.mark.skipif(not (LEGACY / "res_shrink.json").exists(), reason="res_shrink.json is not in git")
@pytest.mark.parametrize("key", ["pedestre|GEO regen", "VSAT fixo|LEO600 regen"])
def test_res_shrink(key):
    """Recompute two rows of legacy/res_shrink.json with the port."""
    ref = json.loads((LEGACY / "res_shrink.json").read_text())[key]
    kw = dict(slots=80_000, tau_c_ms=ref["tau_c_ms"], sigma_db=4.0, slot_ms=0.5)

    def mean(pol, **p):
        rs = [run(pol, seed=s, **kw, **p) for s in (1, 2, 3)]
        return sum(r["throughput"] for r in rs) / 3, sum(r["bler"] for r in rs) / 3

    assert mean("genie")[0] == pytest.approx(ref["genie"], abs=1e-12)
    if ref["olla_step"] is not None:
        v, _ = mean("olla", delay=ref["atraso_slots"], step_up=ref["olla_step"])
        assert v == pytest.approx(ref["olla"], abs=1e-12)
    v, _ = mean("shrink", delay=ref["atraso_slots"], margin_db=ref["shrink_margem"])
    assert v == pytest.approx(ref["shrink"], abs=1e-12)


@pytest.mark.slow
def test_section3_numbers():
    """Reference OLLA, pedestrian: 3.26 -> 1.19 bit/s/Hz; BLER 10% -> ~35% (delay 0 -> 541 ms).

    The preliminary summary cited 32% BLER at 541 ms; with the prototype and seeds
    1-3 the reproduced value is 35%. Discrepancy recorded in the Phase 1 report.
    """
    kw = dict(policy="olla", tau_c_ms=76.0, sigma_db=4.0, slot_ms=0.5, slots=80_000)
    r0 = [run(delay=0, seed=s, **kw) for s in (1, 2, 3)]
    r1 = [run(delay=1082, seed=s, **kw) for s in (1, 2, 3)]
    v0, b0 = (sum(r[k] for r in r0) / 3 for k in ("throughput", "bler"))
    v1, b1 = (sum(r[k] for r in r1) / 3 for k in ("throughput", "bler"))
    assert v0 == pytest.approx(3.26, abs=0.02) and b0 == pytest.approx(0.10, abs=0.01)
    assert v1 == pytest.approx(1.19, abs=0.02) and b1 == pytest.approx(0.35, abs=0.01)
