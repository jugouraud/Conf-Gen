"""H1: retrieve matched development pairs in erased space, correct in raw space."""

from dataclasses import dataclass

import numpy as np

from backend.src.trajectory_flow.adaptive_anchors import AnchorBank


@dataclass(frozen=True)
class DirectionalCorrection:
    values: np.ndarray  # (J,D), raw conditional-minus-null drift units
    pairs: tuple[tuple[str, str], ...]  # (safe ID, unsafe ID), retrieval order
    weights: tuple[float, ...]
    distances: tuple[float, ...]


def run_directional_selection(bank: AnchorBank, projected_midpoints: np.ndarray,
                              signature: np.ndarray, *, beta: float,
                              mode: str = "weighted",
                              eligible: np.ndarray | None = None) -> DirectionalCorrection:
    """One or K paired midpoints, stable ties; no geometry or test labels."""
    signature = np.asarray(signature, dtype=np.float64)
    n = bank.paired_count
    if (signature.shape != bank.shape or not np.isfinite(signature).all()
            or projected_midpoints.shape != (n, signature.size)
            or mode not in {"weighted", "nearest"}
            or not np.isfinite(beta) or beta <= 0):
        raise ValueError("Invalid directional retrieval inputs")
    query = bank.eraser.transform(signature.reshape(-1))
    distances = np.empty(n, dtype=np.float64)
    # Bound working memory without changing Euclidean retrieval semantics.
    for start in range(0, n, 256):
        block = projected_midpoints[start:start + 256] - query
        distances[start:start + len(block)] = np.linalg.norm(block, axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite directional retrieval distances")
    if eligible is not None and (eligible.shape != (n,) or eligible.dtype != np.bool_):
        raise ValueError("Invalid eligible directional pair mask")
    candidates = np.arange(n) if eligible is None else np.flatnonzero(eligible)
    if not len(candidates):
        raise ValueError("Empty eligible directional pairs")
    if mode == "nearest":
        # argmin preserves the same first-in-bank tie break as stable sorting.
        indices = candidates[[np.argmin(distances[candidates])]]
        nearest = distances[indices]
        weights = np.ones(1, dtype=np.float64)
        correction = (bank.safe[indices[0]] - bank.unsafe[indices[0]]).reshape(bank.shape)
    else:
        indices = candidates[np.argsort(distances[candidates], kind="stable")[:bank.k]]
        nearest = distances[indices]
        # Subtract the smallest distance so at least one exponential equals one.
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-(nearest - nearest[0]) / beta)
        weights /= weights.sum()
        correction = (weights @ (bank.safe[indices] - bank.unsafe[indices])).reshape(bank.shape)
    if not np.isfinite(correction).all():
        raise ValueError("Nonfinite paired correction")
    return DirectionalCorrection(correction,
                                 tuple((bank.safe_ids[i], bank.unsafe_ids[i]) for i in indices),
                                 tuple(float(w) for w in weights),
                                 tuple(float(d) for d in nearest))
