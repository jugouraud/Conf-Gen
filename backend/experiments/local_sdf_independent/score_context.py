"""H1: independent context KNN followed by original-space signature distance."""

from dataclasses import dataclass

import numpy as np

from backend.src.codre.score_anchor_distances import aggregate_anchor_distances

# metres, m/s: fixed engineering scales, not fitted on calibration or test.
# Goal and road-centre y are in the current ego frame; scale both in metres.
CONTEXT_SCALES = np.array([1., .25, 1., 1., 1., 3., 1.1, .5])
CONTEXT_SCALES.setflags(write=False)


def context_features(scene) -> np.ndarray:
    """Straight-road features, followed by circle features only if present."""
    if scene.circles.shape not in ((0, 3), (1, 3)):
        raise ValueError('Expected zero or one obstacle')
    low, high = scene.polygon[:, 1].min(), scene.polygon[:, 1].max()
    value = np.r_[scene.goal[0], scene.speed, high-low, scene.goal[1],
                  (low+high)/2, scene.circles.ravel()]
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite geometric context')
    return value


@dataclass(frozen=True)
class ClassBank:
    ids: tuple[str, ...]
    contexts: tuple
    features: np.ndarray  # (N, 5) clear or (N, 8) obstacle, physical units
    signatures: np.ndarray  # (N, J, D), fixed probes


@dataclass(frozen=True)
class LocalScores:
    safe: float
    unsafe: float | None
    safe_indices: tuple[int, ...]
    unsafe_indices: tuple[int, ...]
    nearest_safe: int


def run_context_scoring(query: np.ndarray, signature: np.ndarray,
                        safe: ClassBank, unsafe: ClassBank | None, k: int, *,
                        k_unsafe: int | None = None) -> LocalScores:
    """K is safe-class size; unsafe defaults to K. Stable bank order breaks ties.

    Distances use the same min(Frobenius / sqrt(J)) score as the existing
    euclidean detector. No query label or generated XY enters retrieval.
    """
    query = np.asarray(query, dtype=float)
    signature = np.asarray(signature, dtype=float)
    dimensions = 5 if unsafe is None else 8
    if (query.shape != (dimensions,) or signature.ndim != 2 or not signature.size
            or not np.isfinite(query).all() or not np.isfinite(signature).all()):
        raise ValueError('Invalid context or probe signature')
    selected, values, nearest = [], [], []
    sizes = ((safe, k),) if unsafe is None else ((safe, k), (unsafe, k if k_unsafe is None else k_unsafe))
    for bank, count in sizes:
        n = len(bank.ids)
        if (not 1 <= count <= n or len(bank.contexts) != n or len(set(bank.ids)) != n
                or bank.features.shape != (n, dimensions) or bank.signatures.shape != (n, *signature.shape)
                or not np.isfinite(bank.features).all() or not np.isfinite(bank.signatures).all()):
            raise ValueError('Invalid independent bank or context K')
        context_distance = np.linalg.norm((bank.features-query)/CONTEXT_SCALES[:dimensions], axis=1)
        indices = np.argsort(context_distance, kind='stable')[:count]
        distances = np.linalg.norm((bank.signatures[indices]-signature).reshape(count, -1), axis=1) / np.sqrt(len(signature))
        selected.append(tuple(map(int, indices)))
        values.append(float(aggregate_anchor_distances(distances, {'method': 'euclidean'})))
        nearest.append(int(indices[np.lexsort((indices, distances))[0]]))
    if unsafe is None:
        return LocalScores(values[0], None, selected[0], (), nearest[0])
    return LocalScores(*values, *selected, nearest[0])
