"""CQI feedback.

Prototype: continuous, ideal CQI (the SNR itself, no quantization or error),
measured in the source slot and available `delay` slots later.
"""


def source_slot(t, delay, period=1):
    """Slot in which the most recent CQI available at slot t was measured."""
    src = max(t - delay, 0)
    if period > 1:
        src = (src // period) * period
    return src
