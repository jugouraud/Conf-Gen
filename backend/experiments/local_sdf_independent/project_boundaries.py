"""H1: constrained XY-node projection in the validator's cubic representation."""

import numpy as np
from scipy.interpolate import CubicSpline


def run_boundary_projection(path: np.ndarray, goal: np.ndarray, speed: float,
                            dt: float, *, smoothness: float = 0.) -> np.ndarray:
    """Project (H+1, 2) metre nodes; dt in seconds, speed in m/s.

    Minimize squared node displacement plus smoothness times squared third
    differences. Constrain the actual not-a-knot interpolant used by the
    physical validator: start/end XY, initial velocity (speed, 0), and
    initial lateral acceleration zero. This is not a collision or dynamics
    certificate. Caller must revalidate the projected path in the real scene.
    """
    path = np.asarray(path, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    if (path.ndim != 2 or path.shape[1] != 2 or not 5 <= len(path) <= 129
            or goal.shape != (2,) or not np.isfinite(path).all()
            or not np.isfinite(goal).all() or not np.isfinite(speed) or speed <= 0
            or not np.isfinite(dt) or not 0 < dt <= 2
            or not np.isfinite(smoothness) or not 0 <= smoothness <= 1000):
        raise ValueError('Invalid boundary projection inputs')

    # Use dimensionless knot indices for conditioning; d/di = dt*d/dt.
    identity = np.eye(len(path))
    basis = CubicSpline(np.arange(len(path)), identity, axis=0)
    common = np.stack((identity[0], identity[-1], basis(0., 1)))
    lateral = np.vstack((common, basis(0., 2)))
    third = np.diff(identity, n=3, axis=0)
    metric = identity + smoothness * (third.T @ third)
    unconstrained = np.linalg.solve(metric, path)
    projected = np.empty_like(path)
    for axis, constraints, target in (
        (0, common, np.array([0., goal[0], speed * dt])),
        (1, lateral, np.array([0., goal[1], 0., 0.])),
    ):
        response = np.linalg.solve(metric, constraints.T)
        correction = np.linalg.solve(constraints @ response,
                                     target - constraints @ unconstrained[:, axis])
        projected[:, axis] = unconstrained[:, axis] + response @ correction
        if not np.allclose(constraints @ projected[:, axis], target, rtol=0, atol=1e-9):
            raise FloatingPointError('Boundary projection constraint residual')
    if not np.isfinite(projected).all():
        raise FloatingPointError('Nonfinite boundary projection')
    return projected
