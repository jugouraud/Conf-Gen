"""H1: nearest paired correction using development-fitted relative geometry."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.experiments.trajectory_flow.anchor_data import context_from_scene, iter_records
from backend.experiments.trajectory_flow.directional_selection import DirectionalCorrection
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Context
from backend.src.expert.scenes import Scene
from backend.src.trajectory_flow.adaptive_anchors import AnchorBank

GEOMETRY_MODES = ("off", "leace", "geometry", "hybrid", "aligned")
GEOMETRY_WEIGHT = 0.5
MIN_CHORD_M = 1e-9


@dataclass(frozen=True)
class GeometryGroup:
    indices: np.ndarray
    frames: np.ndarray  # (N,2,2), local axes as columns in world XY
    features: np.ndarray  # (N,F), standardized within obstacle-count stratum
    mean: np.ndarray
    std: np.ndarray
    leace_scale: float
    geometry_scale: float


@dataclass(frozen=True)
class GeometryChoice:
    correction: DirectionalCorrection
    leace_distance: float
    geometry_distance: float  # standardized Euclidean, before group-scale division


def _relative_geometry(context: Context) -> tuple[np.ndarray, np.ndarray] | None:
    start = np.asarray(context.state[:2], dtype=np.float64)
    chord = np.asarray(context.goal, dtype=np.float64) - start
    length = float(np.linalg.norm(chord))
    if not np.isfinite(length):
        raise ValueError("Nonfinite endpoint distance")
    if length <= MIN_CHORD_M:
        return None
    axis = chord / length
    frame = np.column_stack((axis, [-axis[1], axis[0]]))
    # Three physical prediction nodes, not diffusion-time observations.
    nodes = [0, context.horizon // 2, context.horizon]
    obstacles = []
    for obstacle in context.obstacles:
        relative = (np.asarray(obstacle.centers)[nodes] - start) @ frame / length
        obstacles.append((*relative.ravel(), obstacle.radius / length))
    # Canonical order is invariant to the incoming obstacle list order.
    feature = np.asarray([length, *(v for row in sorted(obstacles) for v in row)])
    if not np.isfinite(feature).all():
        raise ValueError("Nonfinite relative geometry")
    return feature, frame


def _rms_scale(rows: np.ndarray) -> float:
    # RMS distance between two independently drawn development rows.
    scale = float(np.sqrt(2.0 * np.var(rows, axis=0).sum()))
    if not np.isfinite(scale):
        raise ValueError("Nonfinite development distance scale")
    return scale if scale > 0 else 1.0


def build_geometry_bank(contexts: list[Context], projected_midpoints: np.ndarray) -> dict[int, GeometryGroup]:
    """Fit once on paired development contexts, never on query/test statistics."""
    if (projected_midpoints.ndim != 2 or len(contexts) != len(projected_midpoints)
            or not np.isfinite(projected_midpoints).all()):
        raise ValueError("Geometry and projected midpoint rows differ")
    groups = {}
    for index, context in enumerate(contexts):
        geometry = _relative_geometry(context)
        if geometry is not None:
            feature, frame = geometry
            groups.setdefault(len(context.obstacles), []).append((index, feature, frame))
    result = {}
    for count, rows in groups.items():
        indices, features, frames = zip(*rows, strict=True)
        indices = np.asarray(indices, dtype=np.int64)
        features = np.stack(features)
        mean, std = features.mean(axis=0), features.std(axis=0)
        # Constant coordinates retain their natural units rather than divide by zero.
        std = np.where(std > 1e-12, std, 1.0)
        standardized = (features - mean) / std
        result[count] = GeometryGroup(indices, np.stack(frames), standardized, mean, std,
                                     _rms_scale(projected_midpoints[indices]),
                                     _rms_scale(standardized))
    return result


def load_geometry_bank(inputs, pairs: Path, reference: dict,
                       projected_midpoints: np.ndarray) -> dict[int, GeometryGroup]:
    """Use original paired metadata, checking the frozen bank order and receipt."""
    source = pairs / "pairs.jsonl"
    if calculate_file_sha256(source) != reference["pairs_sha256"]:
        raise ValueError("Reference pair file changed")
    bank = inputs.bank
    contexts = []
    ids = zip(bank.safe_ids[:bank.paired_count], bank.unsafe_ids, strict=True)
    for row, (safe_id, unsafe_id) in zip(iter_records(source), ids, strict=True):
        if row["valid"]["sample_id"] != safe_id or row["failed"]["sample_id"] != unsafe_id:
            raise ValueError("Geometry pair IDs differ from frozen bank order")
        contexts.append(context_from_scene(Scene.from_record(row["observation"]), inputs.config))
    if calculate_file_sha256(source) != reference["pairs_sha256"]:
        raise ValueError("Reference pair file changed while loading geometry")
    return build_geometry_bank(contexts, projected_midpoints)


def _align(values: np.ndarray, scale: np.ndarray, reference_frame: np.ndarray,
           query_frame: np.ndarray) -> np.ndarray:
    # Latent residual is standardized global XY spline coefficients. Means
    # cancel for derivatives; each knot has its own XY scale. The endpoint
    # metadata must never rotate or receive a nonzero velocity.
    scale = np.asarray(scale, dtype=np.float64)
    if (scale.ndim != 2 or scale.shape[1] != 2 or 4 + scale.size != values.shape[1]
            or not np.isfinite(scale).all() or np.any(scale <= 0)
            or np.any(values[:, :4] != 0)):
        raise ValueError("Invalid normalized XY correction for alignment")
    physical = values[:, 4:].reshape(len(values), *scale.shape) * scale
    aligned = (physical @ reference_frame @ query_frame.T) / scale
    return np.concatenate((values[:, :4], aligned.reshape(len(values), -1)), axis=1)


def run_geometry_selection(bank: AnchorBank, projected_midpoints: np.ndarray,
                           groups: dict[int, GeometryGroup], context: Context,
                           signature: np.ndarray, *, mode: str,
                           target_scale: np.ndarray) -> GeometryChoice | None:
    """Stable nearest pair in one stratum; no final-test labels or trajectories."""
    signature = np.asarray(signature, dtype=np.float64)
    if (mode not in GEOMETRY_MODES[1:] or signature.shape != bank.shape
            or not np.isfinite(signature).all()
            or projected_midpoints.shape != (bank.paired_count, signature.size)):
        raise ValueError("Invalid geometry retrieval inputs")
    group = groups.get(len(context.obstacles))
    geometry = _relative_geometry(context)
    if group is None or geometry is None:
        return None
    feature, query_frame = geometry
    geometric = np.linalg.norm(group.features - (feature - group.mean) / group.std, axis=1)
    query = bank.eraser.transform(signature.reshape(-1))
    leace = np.empty(len(group.indices), dtype=np.float64)
    for start in range(0, len(group.indices), 256):
        indices = group.indices[start:start + 256]
        leace[start:start + len(indices)] = np.linalg.norm(projected_midpoints[indices] - query, axis=1)
    if not np.isfinite(leace).all() or not np.isfinite(geometric).all():
        raise ValueError("Nonfinite geometry retrieval distances")
    if mode == "leace":
        ranking = leace
    elif mode == "geometry":
        ranking = geometric / group.geometry_scale
    else:
        ranking = ((1 - GEOMETRY_WEIGHT) * leace / group.leace_scale
                   + GEOMETRY_WEIGHT * geometric / group.geometry_scale)
    if not np.isfinite(ranking).all():
        raise ValueError("Nonfinite combined retrieval distance")
    local = int(np.argmin(ranking))
    index = int(group.indices[local])
    values = (bank.safe[index] - bank.unsafe[index]).reshape(bank.shape)
    if mode == "aligned":
        values = _align(values, target_scale, group.frames[local], query_frame)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite geometry directional correction")
    correction = DirectionalCorrection(values, ((bank.safe_ids[index], bank.unsafe_ids[index]),),
                                       (1.0,), (float(ranking[local]),))
    return GeometryChoice(correction, float(leace[local]), float(geometric[local]))
