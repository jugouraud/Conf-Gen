"""Analytic spline bicycle feasibility and conservative continuous clearance."""

from functools import lru_cache
from math import comb

import numpy as np
from numpy.polynomial import Polynomial

from backend.src.trajectory_flow.generate_local_scenes import Grid, LocalScene, forbidden_distance


@lru_cache(maxsize=32)
def _bernstein_transform(degree: int, intervals: int) -> np.ndarray:
    """Power-to-Bernstein maps on equal subintervals of normalized time."""
    h = 1 / intervals
    a = np.arange(intervals) * h
    matrix = np.zeros((intervals, degree + 1, degree + 1))
    for i in range(degree + 1):
        for j in range(degree + 1):
            for k in range(min(i, j) + 1):
                matrix[:, i, j] += (comb(j, k) * a ** (j - k) * h**k
                                    * comb(i, k) / comb(degree, k))
    matrix.setflags(write=False)
    return matrix


def _bounds(poly: Polynomial, intervals: int) -> tuple[np.ndarray, np.ndarray]:
    coefficients = _bernstein_transform(poly.degree(), intervals) @ poly.coef
    # Small conservative floating-point guard; not interval-arithmetic rounding.
    pad = 1e-9 * (1 + np.abs(poly.coef).sum())
    return coefficients.min(axis=1) - pad, coefficients.max(axis=1) + pad


def _abs_bound(poly: Polynomial, intervals: int) -> np.ndarray:
    low, high = _bounds(poly, intervals)
    return np.maximum(np.abs(low), np.abs(high))


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def run_reference_validation(scene: LocalScene, path: tuple[Polynomial, Polynomial],
                             settings, vehicle, *, grid: Grid | None = None) -> tuple[dict, np.ndarray | None]:
    """Validate the actual continuous polynomial, not just exported waypoints.

    The nonholonomic bicycle witness is analytic: heading=atan2(y',x'),
    speed=||p'||, steering=atan(L*curvature). Controls are v' and steering'.
    Polynomial Bernstein hulls bound derivatives throughout each interval;
    conservative numerical guards are not a formal floating-point certificate.
    """
    h, dt = settings.horizon, settings.dt
    duration = h * dt
    count = h * vehicle.substeps
    velocity = tuple(p.deriv() / duration for p in path)
    acceleration = tuple(p.deriv() / duration for p in velocity)
    jerk = tuple(p.deriv() / duration for p in acceleration)
    speed2 = _dot(velocity, velocity)
    speed_low, speed_high = _bounds(speed2, count)
    forward, _ = _bounds(velocity[0], count)
    if np.any(speed_low <= settings.minimum_speed**2) or np.any(forward <= 0):
        return {"reason": "forward_speed"}, None
    cross = _cross(velocity, acceleration)
    curvature = _abs_bound(cross, count) / speed_low**1.5
    curvature_rate = _abs_bound(_cross(velocity, jerk) * speed2
                               - 3 * cross * _dot(velocity, acceleration), count) / speed_low**2.5
    _, acceleration2 = _bounds(_dot(acceleration, acceleration), count)
    # The total acceleration norm is stricter than the bicycle's tangential bound.
    max_acceleration = min(vehicle.max_acceleration, -vehicle.input_lower[0], vehicle.input_upper[0])
    max_rate = min(vehicle.max_steering_rate, -vehicle.input_lower[1], vehicle.input_upper[1])
    max_steer = min(vehicle.max_steering, -vehicle.state_lower[4], vehicle.state_upper[4])
    if (speed_high.max() > min(vehicle.max_speed, vehicle.state_upper[3])**2
            or speed_low.min() < max(0, vehicle.state_lower[3])**2
            or acceleration2.max() > max_acceleration**2
            or np.arctan(vehicle.wheelbase * curvature).max() > max_steer
            or vehicle.wheelbase * curvature_rate.max() > max_rate):
        return {"reason": "dynamic_limits"}, None
    for i, polynomial in enumerate(path):
        low, high = _bounds(polynomial, count)
        if low.min() < vehicle.state_lower[i] or high.max() > vehicle.state_upper[i]:
            return {"reason": "position_bounds"}, None
        if grid is not None:
            grid_low, grid_high = ((grid.x_min, grid.x_max), (grid.y_min, grid.y_max))[i]
            if low.min() < grid_low or high.max() > grid_high:
                return {"reason": "path_outside_grid"}, None
    heading_bound = np.arctan(_abs_bound(velocity[1], count) / forward).max()
    if heading_bound > min(-vehicle.state_lower[2], vehicle.state_upper[2]):
        return {"reason": "heading_bounds"}, None
    dense_u = np.linspace(0, 1, count + 1)
    dense = np.column_stack([p(dense_u) for p in path])
    distances = forbidden_distance(dense, scene)
    # Distance to the forbidden set is 1-Lipschitz in free space. Every point
    # lies within v_max * delta_t/2 of one endpoint of its dense interval.
    lower = np.minimum(distances[:-1], distances[1:]) - np.sqrt(speed_high) * duration / (2 * count)
    clearance = float(lower.min() - vehicle.footprint_radius - vehicle.integration_margin)
    if clearance < settings.clearance:
        return {"reason": "clearance"}, None
    if (not np.allclose(dense[0], 0, atol=1e-8, rtol=0)
            or not np.allclose(dense[-1], scene.goal, atol=1e-8, rtol=0)
            or not np.allclose([p(0) for p in velocity], [scene.speed, 0], atol=1e-8, rtol=0)
            or abs(cross(0)) > 1e-8):
        return {"reason": "endpoint_or_initial_state"}, None
    if np.linalg.norm(scene.goal) < settings.minimum_progress:
        return {"reason": "progress"}, None
    u = dense_u[::vehicle.substeps]
    v = np.column_stack([p(u) for p in velocity])
    speed = np.linalg.norm(v, axis=1)
    steering = np.arctan(vehicle.wheelbase * cross(u) / speed**3)
    states = np.column_stack((dense[::vehicle.substeps], np.arctan2(v[:, 1], v[:, 0]), speed, steering))
    return {"reason": "accepted", "clearance_lower_m": clearance,
            "max_speed_upper_mps": float(np.sqrt(speed_high.max())),
            "max_acceleration_upper_mps2": float(np.sqrt(acceleration2.max())),
            "max_curvature_upper_inv_m": float(curvature.max())}, states
