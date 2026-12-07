"""Simplified prototype MCS table and logistic BLER curve.

Values inherited from legacy/la_sim.py. Approximation: these are not the
TS 38.214 tables nor LDPC curves; to be replaced in simulator v2.
"""
import numpy as np

# spectral efficiency (bit/s/Hz) and SNR (dB) at which BLER is 10%
SE = np.array([0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.6953,
               1.9141, 2.1602, 2.4063, 2.5703, 2.7305, 3.0293, 3.3223,
               3.6094, 3.9023, 4.2129, 4.5234, 4.8164, 5.1152, 5.3320, 5.5547])
SNR10 = np.array([-6.0, -4.5, -3.0, -1.5, 0.0, 1.5, 2.5, 3.5, 4.7, 5.9,
                  6.8, 7.6, 8.9, 10.2, 11.5, 12.8, 14.2, 15.6, 17.0,
                  18.5, 19.8, 21.5])
K_SLOPE = 1.5                           # BLER curve slope, per dB
SNR50 = SNR10 - np.log(9.0) / K_SLOPE   # 50% BLER point


def bler(gamma_db, mcs):
    """Block error probability of MCS `mcs` at SNR `gamma_db`."""
    return 1.0 / (1.0 + np.exp(K_SLOPE * (gamma_db - SNR50[mcs])))


def choose_mcs(snr_est_db):
    """Highest MCS whose 10% threshold fits within the estimated SNR."""
    ok = np.nonzero(SNR10 <= snr_est_db)[0]
    return int(ok[-1]) if ok.size else 0
