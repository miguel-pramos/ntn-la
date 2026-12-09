"""Per-slot loop: delayed CQI -> estimate -> MCS -> success against the true channel."""
from sim import channel, cqi, mcs, policies

import numpy as np


def simulate(pol, snr, delay, rng, cqi_period=1, warmup=10_000, cqi_meas=None):
    """Run the policy over the SNR series. ACK/NACK arrives `delay` slots later (min. 1).

    `cqi_meas` is the series of measured CQI (SNR plus measurement error), indexed by
    the slot in which it was measured; None means ideal CQI (cqi_meas = snr).
    """
    if cqi_meas is None:
        cqi_meas = snr
    pending = {}                    # arrival slot -> list of successes
    se_sum, n_tx, n_err = 0.0, 0, 0
    for t in range(len(snr)):
        for ok in pending.pop(t, ()):
            pol.on_ack(ok)
        est = pol.estimate(snr[t], cqi_meas[cqi.source_slot(t, delay, cqi_period)])
        m = mcs.choose_mcs(est)
        ok = rng.random() > mcs.bler(snr[t], m)
        if t >= warmup:
            n_tx += 1
            n_err += (not ok)
            se_sum += mcs.SE[m] if ok else 0.0
        if pol.uses_ack:
            pending.setdefault(t + max(delay, 1), []).append(ok)
    return {"throughput": se_sum / max(n_tx, 1), "bler": n_err / max(n_tx, 1), "n": n_tx}


def run(policy="olla", delay=0, tau_c_ms=76.0, sigma_db=4.0, slot_ms=0.5,
        slots=120_000, target_bler=0.10, step_up=0.1, ratio=None,
        margin_db=0.0, report_period=1, seed=0, warmup=10_000, mean_db=12.0, sigma_cqi_db=0.0):
    """Same interface as legacy/la_sim.run (delay in slots).

    sigma_cqi_db: std (dB) of the zero-mean Gaussian CQI measurement error. Drawn once
    per measured slot, from its own generator so that the channel and ACK draws are
    the same for every sigma_cqi_db (common random numbers).
    """
    rng = np.random.default_rng(seed)
    snr = channel.ar1(slots, tau_c_ms, sigma_db, slot_ms, rng, mean_db)
    rng_cqi = np.random.default_rng([seed, 1])
    cqi_series = snr + sigma_cqi_db * rng_cqi.standard_normal(slots)
    pol = policies.create(policy, delay=delay, tau_c_ms=tau_c_ms, slot_ms=slot_ms,
                          mean_db=mean_db, target_bler=target_bler,
                          step_up=step_up, ratio=ratio, margin_db=margin_db)
    return simulate(pol, snr, delay, rng, report_period, warmup, cqi_series)
