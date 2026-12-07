"""Link adaptation policies.

At slot t each policy receives the true SNR (only the genie uses it) and the
available CQI, and returns the estimated SNR used to choose the MCS.
Policies with `uses_ack` receive (already delayed) ACK/NACK via `on_ack`.
"""
import numpy as np

from sim.channel import rho_ar1


class Policy:
    uses_ack = False

    def estimate(self, snr_now, cqi):
        raise NotImplementedError

    def on_ack(self, ok):
        pass


class Genie(Policy):
    """P1: knows the instantaneous SNR. Upper bound."""

    def estimate(self, snr_now, cqi):
        return snr_now


class CQIMargin(Policy):
    """Delayed CQI minus a fixed margin, no outer loop."""

    def __init__(self, margin_db=0.0):
        self.margin_db = margin_db

    def estimate(self, snr_now, cqi):
        return cqi - self.margin_db


class Blind(Policy):
    """P4: ignores the CQI; long-term mean minus margin."""

    def __init__(self, mean_db, margin_db=0.0):
        self.est = mean_db - margin_db

    def estimate(self, snr_now, cqi):
        return self.est


class Shrinkage(Policy):
    """P5: classical linear prediction for AR(1) with known rho.

    est = mu + rho(d)·(CQI − mu) − margin
    """

    def __init__(self, mean_db, rho_d, margin_db=0.0):
        self.mean_db, self.rho_d, self.margin_db = mean_db, rho_d, margin_db

    def estimate(self, snr_now, cqi):
        return self.mean_db + self.rho_d * (cqi - self.mean_db) - self.margin_db


class OLLA(Policy):
    """P2/P3: delayed CQI + offset adjusted by ACK (+step_up) and NACK (−step_down)."""

    uses_ack = True

    def __init__(self, step_up=0.1, step_down=0.9, lim=(-12.0, 6.0)):
        self.step_up, self.step_down, self.lim = step_up, step_down, lim
        self.offset = 0.0

    def estimate(self, snr_now, cqi):
        return cqi + self.offset

    def on_ack(self, ok):
        self.offset += self.step_up if ok else -self.step_down
        self.offset = float(np.clip(self.offset, *self.lim))


def create(name, *, delay=0, tau_c_ms=76.0, slot_ms=0.5, mean_db=12.0,
           target_bler=0.10, step_up=0.1, ratio=None, margin_db=0.0):
    """Instantiate a policy by the name used in the prototype."""
    if name == "genie":
        return Genie()
    if name == "fixed":
        return CQIMargin(margin_db)
    if name == "blind":
        return Blind(mean_db, margin_db)
    if name == "shrink":
        return Shrinkage(mean_db, rho_ar1(delay * slot_ms, tau_c_ms), margin_db)
    if name == "olla":
        if ratio is None:
            ratio = (1.0 - target_bler) / target_bler
        return OLLA(step_up, step_up * ratio)
    raise ValueError(f"unknown policy: {name}")
