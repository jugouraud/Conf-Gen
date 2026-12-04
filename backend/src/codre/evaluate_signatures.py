"""Compute a conditional-minus-unconditional signature on caller-owned fixed probes."""

from collections.abc import Callable

import numpy as np


Field = Callable[[np.ndarray, float], np.ndarray]


def evaluate_probe_response(
    states: np.ndarray, times: np.ndarray, conditional: Field, unconditional: Field
) -> np.ndarray:
    """Return FP64 (J, *latent_shape); callers freeze model, probes and context.

    Both callables see copies of exactly the same state at the same time.
    Conditions, encoders and latent shapes are application-owned.
    """
    values = []
    for x, t in zip(states, times, strict=True):
        drift = np.asarray(conditional(x.copy(), float(t)))
        baseline = np.asarray(unconditional(x.copy(), float(t)))
        if drift.shape != x.shape or baseline.shape != x.shape:
            raise ValueError("Model field shape mismatch")
        values.append(drift - baseline)
    result = np.asarray(values, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite signature")
    return result
