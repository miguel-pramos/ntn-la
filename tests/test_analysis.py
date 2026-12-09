"""Rule M1: the parameter is chosen on one seed set and evaluated on a disjoint one."""
import numpy as np
import pandas as pd
import pytest

from exp.analysis import breakpoint_delay, config_seeds, crossover_delay, select_and_evaluate, split_seeds
from exp.run_grid import tasks


def rows(policy, value, seed, throughput, bler):
    return dict(tau_c_ms=76.0, delay_slots=84, delay_ms=42.0, policy=policy,
                param=None if value is None else "step_up", value=value, seed=seed,
                throughput=throughput, bler=bler, n=1000)


def toy():
    """Value 0.1 wins on seeds 1-2 by luck; value 0.2 is better on seeds 3-4."""
    r = [rows("genie", None, s, 3.0, 0.05) for s in (1, 2, 3, 4)]
    r += [rows("olla", 0.1, s, 2.5, 0.10) for s in (1, 2)]
    r += [rows("olla", 0.2, s, 2.0, 0.10) for s in (1, 2)]
    r += [rows("olla", 0.1, s, 1.5, 0.20) for s in (3, 4)]
    r += [rows("olla", 0.2, s, 2.2, 0.10) for s in (3, 4)]
    return pd.DataFrame(r)


@pytest.mark.parametrize("sel, ev", [([1, 2], [2, 3]), ([1], [1]), ([1, 2, 3], [3])])
def test_overlapping_seeds_rejected(sel, ev):
    with pytest.raises(ValueError, match="overlap"):
        split_seeds(sel, ev)
    with pytest.raises(ValueError, match="overlap"):
        select_and_evaluate(toy(), sel, ev, bler_max=0.13)


def test_empty_seed_set_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        split_seeds([], [1])


def test_grid_refuses_overlapping_config():
    cfg = dict(seeds_select=[1, 2], seeds_eval=[2, 3], tau_c_ms=[76], delay_slots=[0],
               policies={"genie": {}})
    with pytest.raises(ValueError, match="overlap"):
        list(tasks(cfg))


def test_grid_runs_union_of_seed_sets():
    cfg = dict(seeds_select=[1, 2], seeds_eval=[10, 11], tau_c_ms=[76], delay_slots=[0],
               policies={"genie": {}})
    assert sorted(t["seed"] for t in tasks(cfg)) == [1, 2, 10, 11]


def test_config_with_both_forms_rejected():
    with pytest.raises(ValueError, match="not both"):
        config_seeds(dict(seeds=[1], seeds_select=[2], seeds_eval=[3]))


def test_legacy_config_uses_same_seeds():
    assert config_seeds(dict(seeds=[1, 2, 3])) == ([1, 2, 3], [1, 2, 3])


def test_choice_from_selection_numbers_from_evaluation():
    out = select_and_evaluate(toy(), [1, 2], [3, 4], bler_max=0.13).set_index("policy")
    olla = out.loc["olla"]
    assert olla["value"] == 0.1                       # chosen on seeds 1-2
    assert olla["throughput_sel"] == pytest.approx(2.5)
    assert olla["throughput"] == pytest.approx(1.5)   # measured on seeds 3-4
    assert olla["bler"] == pytest.approx(0.20)        # exceeds bler_max: optimism exposed
    assert olla["n_seeds"] == 2
    assert out.loc["genie", "throughput"] == pytest.approx(3.0)


def test_no_valid_parameter_gives_nan():
    df = toy()
    df.loc[(df.policy == "olla") & df.seed.isin([1, 2]), "bler"] = 0.30
    out = select_and_evaluate(df, [1, 2], [3, 4], bler_max=0.13).set_index("policy")
    assert np.isnan(out.loc["olla", "throughput"])
    assert np.isnan(out.loc["olla", "value"])


def test_missing_seed_rejected():
    with pytest.raises(ValueError, match="missing"):
        select_and_evaluate(toy(), [1, 2], [3, 99], bler_max=0.13)


def olla_grid(bler_of, seeds=range(10), delays=(10.0, 20.0, 30.0, 40.0), values=(0.1, 0.2)):
    """OLLA rows with BLER = bler_of(delay, value, seed)."""
    return pd.DataFrame([dict(tau_c_ms=76.0, delay_slots=int(d * 2), delay_ms=d, policy="olla",
                              param="step_up", value=v, seed=s, throughput=1.0,
                              bler=bler_of(d, v, s), n=1000)
                         for d in delays for v in values for s in seeds])


def test_breakpoint_noiseless():
    # value 0.1 is the better one; its BLER crosses 0.13 between 20 and 30 ms
    df = olla_grid(lambda d, v, s: 0.10 + d / 1000 + (0.05 if v == 0.2 else 0.0) + (0.02 if d >= 30 else 0))
    r = breakpoint_delay(df, bler_max=0.13).iloc[0]
    assert r["d_star_ms"] == 30.0 and r["last_valid_ms"] == 20.0
    assert r["ci_low_ms"] == r["ci_high_ms"] == 30.0
    assert r["p_found"] == 1.0 and r["valid_after"] == 0 and r["n_seeds"] == 10


def test_breakpoint_beyond_grid():
    r = breakpoint_delay(olla_grid(lambda d, v, s: 0.10), bler_max=0.13).iloc[0]
    assert np.isnan(r["d_star_ms"]) and np.isnan(r["ci_high_ms"]) and r["p_found"] == 0.0


def test_breakpoint_uncertain_seeds_widen_ci():
    # at 20 ms half the seeds are bad: mean sits on the limit, bootstrap straddles 20 and 30
    df = olla_grid(lambda d, v, s: {10.0: 0.10, 20.0: 0.13 + (0.02 if s % 2 else -0.02),
                                    30.0: 0.20, 40.0: 0.20}[d])
    r = breakpoint_delay(df, bler_max=0.13).iloc[0]
    assert r["ci_low_ms"] == 20.0 and r["ci_high_ms"] == 30.0


def test_breakpoint_requires_complete_grid():
    df = olla_grid(lambda d, v, s: 0.1).iloc[1:]
    with pytest.raises(ValueError, match="every seed"):
        breakpoint_delay(df, bler_max=0.13)


def test_slots_scale_with_tau_c():
    from exp.run_grid import n_slots
    fixed = dict(slot_ms=0.5, warmup=10_000, duration_tau_c=500, min_measured_slots=70_000)
    assert n_slots(fixed, 2000.0) == 10_000 + 2_000_000
    assert n_slots(fixed, 20.0) == 10_000 + 70_000
    assert n_slots(dict(slots=80_000), 2000.0) == 80_000


def crossover_table(olla):
    """One tau_c, delays 0, 10 and 20 ms, blind fixed at 2.5."""
    return pd.DataFrame({
        "tau_c_ms": [20] * 6,
        "delay_ms": [0, 10, 20] * 2,
        "policy": ["olla"] * 3 + ["blind"] * 3,
        "throughput": olla + [2.5] * 3,
    })


@pytest.mark.parametrize("olla, expected", [
    ([3.0, 2.0, 1.0], 10),            # loses on throughput
    ([3.0, 2.8, np.nan], 20),         # no valid parameter counts as a loss
    ([3.0, 2.8, 2.6], np.nan),        # never loses
])
def test_crossover_delay(olla, expected):
    r = crossover_delay(crossover_table(olla)).iloc[0]
    np.testing.assert_equal(r["d_star_ms"], expected)


def test_sigma_cqi_kept_apart():
    """Rows with different CQI error must never be averaged together."""
    a, b = toy(), toy()
    a["sigma_cqi_db"], b["sigma_cqi_db"] = 0.0, 2.0
    b.loc[b.policy == "olla", "bler"] = 0.30          # every OLLA value invalid at sigma = 2
    out = select_and_evaluate(pd.concat([a, b]), [1, 2], [3, 4], bler_max=0.13)
    olla = out[out.policy == "olla"].set_index("sigma_cqi_db")
    assert len(out) == 4                              # (genie, olla) x 2 sigmas
    assert olla.loc[0.0, "value"] == 0.1
    assert np.isnan(olla.loc[2.0, "throughput"])
    assert (out.n_seeds.dropna() == 2).all()


def test_breakpoint_per_sigma():
    a = olla_grid(lambda d, v, s: 0.10)
    b = olla_grid(lambda d, v, s: 0.20 if d >= 30 else 0.10)
    a["sigma_cqi_db"], b["sigma_cqi_db"] = 0.0, 1.0
    r = breakpoint_delay(pd.concat([a, b]), bler_max=0.13).set_index("sigma_cqi_db")
    assert np.isnan(r.loc[0.0, "d_star_ms"])
    assert r.loc[1.0, "d_star_ms"] == 30.0


def test_results_without_sigma_are_ideal_cqi():
    out = select_and_evaluate(toy(), [1, 2], [3, 4], bler_max=0.13)
    assert (out.sigma_cqi_db == 0.0).all()


def test_grid_sigma_axis():
    base = dict(seeds_select=[1], seeds_eval=[2], tau_c_ms=[76], delay_slots=[0],
                policies={"genie": {}})
    assert {t["sigma_cqi_db"] for t in tasks(base)} == {0.0}           # old configs
    assert sorted(t["sigma_cqi_db"] for t in tasks({**base, "sigma_cqi_db": [0, 2]})) == [0, 0, 2, 2]
