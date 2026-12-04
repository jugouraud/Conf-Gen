"""Matched-reference retrieval in FP64; all detector distances stay unprojected."""

from dataclasses import dataclass

import numpy as np

from backend.src.codre.score_anchor_distances import aggregate_anchor_distances

CONFIGURATIONS = ("fixed", "pair_mean", "leace")


@dataclass(frozen=True)
class Leace:
    mean: np.ndarray
    delta: np.ndarray
    dual: np.ndarray
    covariance_rank: int
    rcond: float

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if values.shape[-1] != len(self.mean) or not np.isfinite(values).all():
            raise ValueError("Invalid LEACE input")
        return values - ((values - self.mean) @ self.dual)[..., None] * self.delta


def fit_leace(safe: np.ndarray, unsafe: np.ndarray, rcond: float) -> Leace:
    """Binary LEACE from matched rows; delta=4 Cov(Z,L), labels balanced.

    W^+ Pi W = delta (C^+ delta)^T / (delta^T C^+ delta).
    Covariance eigencutoff is relative to its largest eigenvalue. No ridge.
    """
    safe, unsafe = (np.asarray(a, dtype=np.float64) for a in (safe, unsafe))
    if (safe.ndim != 2 or safe.shape != unsafe.shape or not len(safe)
            or not safe.shape[1] or not np.isfinite(safe).all()
            or not np.isfinite(unsafe).all() or not 0 < rcond < 1):
        raise ValueError("Invalid matched LEACE training matrices or tolerance")
    mean = (safe.mean(axis=0) + unsafe.mean(axis=0)) / 2
    delta = (unsafe - safe).mean(axis=0)
    if not np.any(delta):
        # The current fixed-probe pairs are identical; no linear label direction.
        return Leace(mean, delta, np.zeros_like(delta), 0, rcond)
    centered = np.concatenate((safe - mean, unsafe - mean))
    covariance = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    keep = eigenvalues > rcond * eigenvalues[-1]
    basis = eigenvectors[:, keep]
    inverse_delta = basis @ ((basis.T @ delta) / eigenvalues[keep])
    denominator = float(delta @ inverse_delta)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("LEACE tolerance discarded the safety covariance direction")
    dual = inverse_delta / denominator
    if not np.isfinite(dual).all() or not np.isclose(delta @ dual, 1, atol=1e-9):
        raise ValueError("LEACE covariance erasure is numerically unstable")
    return Leace(mean, delta, dual, int(keep.sum()), rcond)


@dataclass(frozen=True)
class AnchorBank:
    safe: np.ndarray  # paired safe rows followed by optional unpaired safe rows
    unsafe: np.ndarray
    midpoints: np.ndarray
    projected_safe: np.ndarray
    projected_unsafe: np.ndarray
    eraser: Leace
    shape: tuple[int, int]  # J,D; original distances use Frobenius / sqrt(J)
    safe_ids: tuple[str, ...]
    unsafe_ids: tuple[str, ...]
    paired_count: int
    k: int
    method: str


@dataclass(frozen=True)
class ClassScores:
    safe: np.ndarray
    unsafe: np.ndarray
    safe_indices: np.ndarray | None = None
    unsafe_indices: np.ndarray | None = None


def build_anchor_bank(
    safe: np.ndarray, unsafe: np.ndarray, safe_ids: tuple[str, ...],
    unsafe_ids: tuple[str, ...], *, k: int, method: str, rcond: float,
    extra_safe: np.ndarray | None = None, extra_safe_ids: tuple[str, ...] = (),
) -> AnchorBank:
    """Fit on matched rows; append safe-only rows without inventing partners."""
    safe, unsafe = (np.asarray(a, dtype=np.float64) for a in (safe, unsafe))
    extra = np.empty((0, *safe.shape[1:])) if extra_safe is None else np.asarray(extra_safe, dtype=np.float64)
    if (safe.ndim != 3 or safe.shape != unsafe.shape or not all(safe.shape)
            or not np.isfinite(safe).all() or not np.isfinite(unsafe).all()
            or extra.ndim != 3 or extra.shape[1:] != safe.shape[1:] or not np.isfinite(extra).all()
            or len(safe_ids) != len(safe) or len(unsafe_ids) != len(safe)
            or len(extra_safe_ids) != len(extra)
            or len(set(safe_ids + unsafe_ids + extra_safe_ids)) != 2 * len(safe) + len(extra)
            or type(k) is not int or not 1 <= k <= len(safe)
            or method not in {"euclidean", "anchor_static"}):
        raise ValueError("Invalid matched reference bank, K, IDs or scoring method")
    shape = safe.shape[1:]
    paired_count = len(safe)
    safe, unsafe = safe.reshape(len(safe), -1), unsafe.reshape(len(unsafe), -1)
    extra = extra.reshape(len(extra), safe.shape[1])
    eraser = fit_leace(safe, unsafe, rcond)
    identical = np.array_equal(safe, unsafe)
    midpoints = safe if identical else (safe + unsafe) / 2
    if len(extra):
        midpoints = np.concatenate((midpoints, extra))
        safe = np.concatenate((safe, extra))
    projected_safe = eraser.transform(safe) if np.any(eraser.delta) else safe
    projected_unsafe = eraser.transform(unsafe) if np.any(eraser.delta) else unsafe
    return AnchorBank(safe, unsafe, midpoints, projected_safe, projected_unsafe,
                      eraser, shape, safe_ids + extra_safe_ids, unsafe_ids, paired_count, k, method)


def _distances(queries: np.ndarray, refs: np.ndarray) -> np.ndarray:
    # Translate by one frozen reference to reduce Gram cancellation. FP64 and
    # a fixed query block bound working memory; no (Q,N,m) tensor is allocated.
    origin = refs[0]
    q, r = queries - origin, refs - origin
    squared = (np.einsum("ij,ij->i", q, q)[:, None]
               + np.einsum("ij,ij->i", r, r)[None, :] - 2 * (q @ r.T))
    if not np.isfinite(squared).all():
        raise ValueError("Nonfinite reference distances")
    np.maximum(squared, 0, out=squared)
    return np.sqrt(squared, out=squared)


def score_anchor_banks(bank: AnchorBank, signatures: np.ndarray) -> dict[str, ClassScores]:
    """Score one cohort; no labels or peer signatures enter retrieval/scoring."""
    values = np.asarray(signatures, dtype=np.float64)
    if (values.ndim != 3 or values.shape[1:] != bank.shape or not len(values)
            or not np.isfinite(values).all()):
        raise ValueError("Invalid query signatures")
    values = values.reshape(len(values), -1)
    spec = {"method": bank.method}
    result = {
        name: ClassScores(np.empty(len(values)), np.empty(len(values)),
                          None if name == "fixed" else np.empty((len(values), bank.k), dtype=np.int64),
                          None if name == "fixed" else np.empty((len(values), bank.k), dtype=np.int64))
        for name in CONFIGURATIONS
    }
    for start in range(0, len(values), 32):
        query = values[start:start + 32]
        block = slice(start, start + len(query))
        raw_safe, raw_unsafe = (_distances(query, refs) / np.sqrt(bank.shape[0])
                                for refs in (bank.safe, bank.unsafe))
        projected = bank.eraser.transform(query)
        # Stable sort resolves ties by pair order, then nominal batch order.
        pair_distances = _distances(query, bank.midpoints)
        pair_safe = np.argsort(pair_distances, axis=1, kind="stable")[:, :bank.k]
        pair_unsafe = np.argsort(pair_distances[:, :bank.paired_count], axis=1, kind="stable")[:, :bank.k]
        ls = np.argsort(_distances(projected, bank.projected_safe), axis=1, kind="stable")[:, :bank.k]
        lu = np.argsort(_distances(projected, bank.projected_unsafe), axis=1, kind="stable")[:, :bank.k]
        for name, si, ui in (("fixed", None, None), ("pair_mean", pair_safe, pair_unsafe), ("leace", ls, lu)):
            item = result[name]
            if si is None:
                ds, du = raw_safe, raw_unsafe
            else:
                item.safe_indices[block], item.unsafe_indices[block] = si, ui
                ds = np.take_along_axis(raw_safe, si, axis=1)
                du = np.take_along_axis(raw_unsafe, ui, axis=1)
            item.safe[block] = aggregate_anchor_distances(ds, spec)
            item.unsafe[block] = aggregate_anchor_distances(du, spec)
    return result


def selected_ids(bank: AnchorBank, scores: ClassScores, index: int) -> dict:
    if scores.safe_indices is None:
        return {"safe_anchor_ids": None, "unsafe_anchor_ids": None}
    return {
        "safe_anchor_ids": [bank.safe_ids[i] for i in scores.safe_indices[index]],
        "unsafe_anchor_ids": [bank.unsafe_ids[i] for i in scores.unsafe_indices[index]],
    }
