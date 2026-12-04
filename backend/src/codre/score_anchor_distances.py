"""Reduce reference distances and apply class-wise joint admission rules."""

import numpy as np


def aggregate_anchor_distances(distances, spec):
    values = np.asarray(distances, dtype=np.float64)
    if (
        values.ndim not in (1, 2)
        or not values.shape[-1]
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError("Expected finite nonnegative anchor distances")
    if spec["method"] == "euclidean":
        return values.min(axis=-1)
    if spec["method"] == "anchor_static":
        return values.mean(axis=-1)
    logits = -0.5 * (values / spec["bandwidth"]) ** 2
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return (weights * values).sum(axis=-1) / weights.sum(axis=-1)


def joint_flags(d_safe, d_unsafe, r_safe, r_unsafe):
    """Safe boundary is inclusive; the closed unsafe set is rejected."""
    return d_safe > r_safe, d_unsafe <= r_unsafe
