"""Finite-sample order statistics; policies own admissible score domains."""

import math
from collections.abc import Sequence

import numpy as np


def upper_score_quantile(scores: Sequence[float], alpha: float) -> float:
    """Upper finite-sample rank with ties and +inf (failed outputs) retained."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or np.isnan(values).any() or not 0 < alpha < 1:
        raise ValueError("Expected scores without NaN and 0<alpha<1")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else math.inf


def calculate_conformal_cutoff(scores, alpha):
    scores = np.asarray(scores, dtype=np.float64)
    if (
        scores.ndim != 1
        or not len(scores)
        or not np.isfinite(scores).all()
        or not 0 < alpha < 1
    ):
        raise ValueError("Expected finite calibration scores and 0 < alpha < 1")
    return upper_score_quantile(scores, alpha)
