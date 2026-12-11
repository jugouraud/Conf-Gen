"""H1: independent context KNN followed by original-space signature distance."""

from dataclasses import dataclass

import numpy as np

from backend.src.codre.score_anchor_distances import aggregate_anchor_distances
from backend.src.trajectory_flow.generate_local_scenes import wide_road_shape

# Fixed engineering scales, not fitted on calibration or test.
CONTEXT_SCALES = np.array([1., .25, 1., 1., 1., 3., 1.1, .5])
CURVED_CONTEXT_SCALES = np.insert(CONTEXT_SCALES, 5, .025)  # inverse metres
CONTEXT_SCALES.setflags(write=False)
CURVED_CONTEXT_SCALES.setflags(write=False)
VARIABLE_CONTEXT_SCALES = np.insert(CURVED_CONTEXT_SCALES, 6, .025)
VARIABLE_CONTEXT_SCALES.setflags(write=False)
CONTEXT_MODES = ('handcrafted', 'sdf')


def context_features(scene, *, curved: bool = False, variable: bool = False,
                     include_clear: bool = False) -> np.ndarray:
    """Road features, signed bend when enabled, then optional circle features."""
    if scene.circles.shape not in ((0, 3), (1, 3)):
        raise ValueError('Expected zero or one obstacle')
    if curved or variable:
        center, width, curvature, sweep = wide_road_shape(scene.polygon)
        road = [scene.goal[0], scene.speed, width, scene.goal[1], center, curvature]
        if variable:
            road.append(sweep)
        elif sweep != 0.:
            raise ValueError('S-bends require variable context features')
    else:
        low, high = scene.polygon[:, 1].min(), scene.polygon[:, 1].max()
        road = [scene.goal[0], scene.speed, high-low, scene.goal[1], (low+high)/2]
    circle = scene.circles.ravel()
    if include_clear:
        value = np.r_[road, circle if circle.size else np.zeros(3), float(bool(circle.size))]
    else:
        value = np.r_[road, circle]
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite geometric context')
    return value


@dataclass(frozen=True)
class ClassBank:
    ids: tuple[str, ...]
    contexts: tuple
    features: np.ndarray  # handcrafted physical units or learned scene embedding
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
                        k_unsafe: int | None = None, context_mode: str = 'handcrafted',
                        include_clear: bool = False) -> LocalScores:
    """K is safe-class size; unsafe defaults to K. Stable bank order breaks ties.

    Distances use the same min(Frobenius / sqrt(J)) score as the existing
    euclidean detector. No query label or generated XY enters retrieval.
    """
    query = np.asarray(query, dtype=float)
    signature = np.asarray(signature, dtype=float)
    if context_mode == 'sdf':
        # The frozen scene encoder defines a common embedding for both classes.
        # FlowArchitecture requires context_width >= 8.
        dimensions = query.size
        if dimensions < 8:
            raise ValueError('Invalid scene embedding dimension')
        scales = np.ones(dimensions)
    elif context_mode == 'handcrafted':
        base_dimensions = 9 if include_clear else 5 if unsafe is None else 8
        extra = query.size - base_dimensions
        scales_by_extra = (CONTEXT_SCALES, CURVED_CONTEXT_SCALES, VARIABLE_CONTEXT_SCALES)
        if not 0 <= extra < len(scales_by_extra):
            raise ValueError('Invalid context or probe signature')
        dimensions = base_dimensions + extra
        scales = (np.r_[scales_by_extra[extra], 1.] if include_clear
                  else scales_by_extra[extra][:dimensions])
    else:
        raise ValueError('Unknown context mode')
    if (query.shape != (dimensions,) or signature.ndim != 2 or not signature.size
            or not np.isfinite(query).all() or not np.isfinite(signature).all()):
        raise ValueError('Invalid context or probe signature')
    selected = []
    sizes = ((safe, k),) if unsafe is None else ((safe, k), (unsafe, k if k_unsafe is None else k_unsafe))
    for bank, count in sizes:
        n = len(bank.ids)
        if (not 1 <= count <= n or len(bank.contexts) != n or len(set(bank.ids)) != n
                or bank.features.shape != (n, dimensions) or bank.signatures.shape != (n, *signature.shape)
                or not np.isfinite(bank.features).all() or not np.isfinite(bank.signatures).all()):
            raise ValueError('Invalid independent bank or context K')
        context_distance = np.linalg.norm((bank.features-query)/scales, axis=1)
        indices = np.argsort(context_distance, kind='stable')[:count]
        selected.append(tuple(map(int, indices)))
    return score_fixed_neighbors(signature, safe, unsafe, selected[0], selected[1] if unsafe is not None else ())


def score_fixed_neighbors(signature: np.ndarray, safe: ClassBank, unsafe: ClassBank | None,
                          safe_indices: tuple[int, ...], unsafe_indices: tuple[int, ...]) -> LocalScores:
    """Original signature score on already selected, unchanged context neighbours."""
    signature = np.asarray(signature, dtype=float)
    if signature.ndim != 2 or not signature.size or not np.isfinite(signature).all():
        raise ValueError('Invalid probe signature')
    if bool(unsafe_indices) != (unsafe is not None):
        raise ValueError('Invalid unsafe context neighbourhood')
    values, nearest = [], []
    groups = ((safe, safe_indices),) if unsafe is None else ((safe, safe_indices), (unsafe, unsafe_indices))
    for bank, selected in groups:
        indices = np.asarray(selected, dtype=int)
        if not len(indices) or (indices < 0).any() or (indices >= len(bank.ids)).any():
            raise ValueError('Invalid context neighbourhood')
        signatures = bank.signatures[indices]
        if signatures.shape != (len(indices), *signature.shape) or not np.isfinite(signatures).all():
            raise ValueError('Invalid reference signatures')
        distances = np.linalg.norm((signatures-signature).reshape(len(indices), -1), axis=1) / np.sqrt(len(signature))
        values.append(float(aggregate_anchor_distances(distances, {'method': 'euclidean'})))
        nearest.append(int(indices[np.lexsort((indices, distances))[0]]))
    return LocalScores(values[0], None if unsafe is None else values[1], safe_indices, unsafe_indices, nearest[0])
