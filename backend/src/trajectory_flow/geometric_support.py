"""Rotation-invariant static single-obstacle support and physical drift coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeometricSupport:
    vectors: np.ndarray  # (13,2), metres; absent obstacle rows are zero
    frame: np.ndarray  # world axes as columns
    kind: str  # absent, nonblocking, blocking

    @classmethod
    def from_scene(cls, start, goal, obstacle, baseline, clearance: float, road):
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        chord = goal - start
        length = np.linalg.norm(chord)
        if chord.shape != (2,) or not np.isfinite(length) or length <= 1e-9:
            raise ValueError("Geometry requires distinct finite XY endpoints")
        axis = chord / length
        frame = np.column_stack((axis, [-axis[1], axis[0]]))
        road = np.asarray(road, float)
        if road.shape != (10, 2) or not np.isfinite(road).all():
            raise ValueError("Expected five left/right road boundary stations")
        vectors = np.zeros((13, 2))
        vectors[3:] = (road - start) @ frame
        vectors[0, 0] = length
        if obstacle is None:
            return cls(vectors, frame, "absent")
        obstacle, baseline = np.asarray(obstacle, float), np.asarray(baseline, float)
        if (obstacle.shape != (2,) or baseline.ndim != 2 or baseline.shape[1] != 2
                or len(baseline) < 2 or not np.isfinite(obstacle).all()
                or not np.isfinite(baseline).all() or not np.isfinite(clearance)
                or clearance <= 0):
            raise ValueError("Invalid static obstacle or baseline")
        vectors[1:3] = np.stack((obstacle - start, obstacle - goal)) @ frame
        segments = np.diff(baseline, axis=0)
        offset = obstacle - baseline[:-1]
        squared = np.sum(segments**2, axis=1)
        fraction = np.divide(np.sum(offset * segments, axis=1), squared,
                             out=np.zeros_like(squared), where=squared > 0)
        distance = np.linalg.norm(offset - np.clip(fraction, 0, 1)[:, None] * segments, axis=1)
        kind = "blocking" if distance.min() <= clearance else "nonblocking"
        return cls(vectors, frame, kind)

    def signature(self, values: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Convert normalized world drift to chord-frame physical coefficient units."""
        values, scale = np.asarray(values, float), np.asarray(scale, float)
        if (values.ndim != 2 or scale.ndim != 2 or scale.shape[1] != 2
                or values.shape[1] != 4 + scale.size or not np.isfinite(values).all()
                or not np.isfinite(scale).all() or np.any(scale <= 0)
                or np.any(values[:, :4] != 0)):
            raise ValueError("Invalid endpoint-fixed signature or normalization")
        return ((values[:, 4:].reshape(len(values), *scale.shape) * scale)
                @ self.frame).reshape(len(values), -1)


def geometry_scales(vectors: np.ndarray, kind: str) -> np.ndarray:
    """Fit longitudinal/lateral scales separately for each support block (metres)."""
    values = np.asarray(vectors, float)
    if (values.ndim != 3 or values.shape[1:] != (13, 2) or not len(values)
            or not np.isfinite(values).all() or kind not in {"absent", "nonblocking", "blocking"}):
        raise ValueError("Invalid development supports")
    end = 1 if kind == "absent" else 3
    # RMS per-coordinate variation across corresponding stations, not variation
    # between different stations. The floor avoids magnifying numerical noise.
    return np.maximum(np.stack([np.sqrt(values[:, :end].var(axis=0).mean(axis=0)),
                                np.sqrt(values[:, 3:].var(axis=0).mean(axis=0))]), .05)


def geometry_features(vectors: np.ndarray, kind: str, scales: np.ndarray) -> np.ndarray:
    """Euclidean embedding of the 70/30 block-weighted RMS geometry metric."""
    values, scales = np.asarray(vectors, float), np.asarray(scales, float)
    if (values.shape[-2:] != (13, 2) or scales.shape != (2, 2)
            or not np.isfinite(values).all() or not np.isfinite(scales).all()
            or np.any(scales < .05) or kind not in {"absent", "nonblocking", "blocking"}):
        raise ValueError("Invalid geometry metric")
    end = 1 if kind == "absent" else 3
    obs = values[..., :end, :] / scales[0] * np.sqrt(.7 / end)
    road = values[..., 3:, :] / scales[1] * np.sqrt(.3 / 10)
    return np.concatenate((obs, road), axis=-2).reshape(*values.shape[:-2], -1)


def transport_coefficients(values, mean, scale, rotation, *, derivative=False):
    """Affine coordinate transport; means cancel for a velocity, not a state."""
    physical = values.reshape(mean.shape) * scale
    if not derivative:
        physical = physical + mean
    result = physical @ rotation
    if not derivative:
        result = result - mean
    return (result / scale).reshape(values.shape)
