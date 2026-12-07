"""Basic sanity checks for OLLA and the upper bound."""
from sim.link import run


def test_olla_zero_delay_converges_to_target():
    rs = [run("olla", delay=0, slots=60_000, seed=s) for s in (1, 2)]
    bler = sum(r["bler"] for r in rs) / len(rs)
    assert 0.09 <= bler <= 0.11


def test_genie_beats_delayed_olla():
    g = run("genie", slots=30_000, seed=3)["throughput"]
    o = run("olla", delay=84, slots=30_000, seed=3)["throughput"]
    assert g >= o
