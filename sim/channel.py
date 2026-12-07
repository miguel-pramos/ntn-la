"""SNR time series.

ar1: prototype proxy. SNR_dB(t) = mean + sigma·x(t), x AR(1) with
correlation exp(-dt/tau_c). Not a 3GPP NTN channel model.
"""
import numpy as np


def rho_ar1(dt_ms, tau_c_ms):
    """Correlation of the AR(1) process after dt_ms."""
    return np.exp(-dt_ms / max(tau_c_ms, 1e-9))


def ar1(slots, tau_c_ms, sigma_db, slot_ms, rng, mean_db=12.0):
    rho = rho_ar1(slot_ms, tau_c_ms)
    x = np.empty(slots)
    x[0] = rng.standard_normal()
    innov = rng.standard_normal(slots) * np.sqrt(1 - rho ** 2)
    for t in range(1, slots):
        x[t] = rho * x[t - 1] + innov[t]
    return mean_db + sigma_db * x
