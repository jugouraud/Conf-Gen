"""Physical diagnostics for emitted XY nodes; no trajectory repair or resampling."""

from math import comb

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.interpolate import CubicSpline

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.src.trajectory_flow.generate_local_scenes import LocalScene, forbidden_distance
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig


def _bounds(coef: np.ndarray) -> tuple[float, float]:
    """Bernstein hull of an ascending power polynomial on [0,1]."""
    n = len(coef) - 1
    b = [sum(coef[k] * comb(j, k) / comb(n, k) for k in range(j + 1))
         for j in range(n + 1)]
    guard = 1e-10 * (1 + np.abs(coef).sum())
    return min(b) - guard, max(b) + guard


def _dot(a, b):
    return poly.polyadd(poly.polymul(a[0], b[0]), poly.polymul(a[1], b[1]))


def _cross(a, b):
    return poly.polysub(poly.polymul(a[0], b[1]), poly.polymul(a[1], b[0]))


def _absolute_bound(coef):
    return max(map(abs, _bounds(coef)))


class PathDiagnostics:
    """A not-a-knot cubic through original nodes, not a modified reference.

    This is a declared continuous interpretation of XY output, not proof of
    actual MPC execution. No boundary velocity is imposed on the generated path.
    """

    def __init__(self, path: np.ndarray, scene: LocalScene, config: LocalDatasetConfig,
                 settings: SafetySettings):
        data, vehicle = config.dataset, config.vehicle
        self.path = np.asarray(path, dtype=np.float64)
        if self.path.shape != (data.horizon + 1, 2) or not np.isfinite(self.path).all():
            raise ValueError("Invalid model reference shape or nonfinite output")
        times = np.arange(data.horizon + 1) * data.dt
        curve = CubicSpline(times, self.path, axis=0)
        start_v, start_a = curve(0., 1), curve(0., 2)
        speed = float(np.linalg.norm(start_v))
        steering = (float(np.arctan(vehicle.wheelbase * (start_v[0] * start_a[1] - start_v[1] * start_a[0]) / speed**3))
                    if speed > 1e-9 else np.inf)
        reasons = []
        if (np.linalg.norm(self.path[0]) > settings.position_tolerance
                or np.linalg.norm(start_v - [scene.speed, 0.]) > settings.velocity_tolerance
                or abs(steering) > settings.steering_tolerance):
            reasons.append("initial_state")
        error = float(np.linalg.norm(self.path[-1] - scene.goal))
        if error > settings.position_tolerance or np.linalg.norm(scene.goal) - error < data.minimum_progress:
            reasons.append("goal_progress")
        self.speed_upper = []
        for i in range(data.horizon):
            # CubicSpline coefficients use local physical seconds; convert to u in [0,1].
            p = curve.c[::-1, i, :].T * data.dt ** np.arange(4)
            v = [poly.polyder(c) / data.dt for c in p]
            a = [poly.polyder(c) / data.dt for c in v]
            j = [poly.polyder(c) / data.dt for c in a]
            lo, hi = _bounds(_dot(v, v))
            self.speed_upper.append(np.sqrt(max(0., hi)))
            for k, coordinate in enumerate(p):
                low, high = _bounds(coordinate)
                grid_low, grid_high = ((config.grid.x_min, config.grid.x_max),
                                       (config.grid.y_min, config.grid.y_max))[k]
                if low < max(vehicle.state_lower[k], grid_low) or high > min(vehicle.state_upper[k], grid_high):
                    reasons.append("position_bounds")
            if lo <= max(data.minimum_speed, vehicle.state_lower[3])**2 or _bounds(v[0])[0] <= 0:
                reasons.append("forward_speed")
                continue
            cross = _cross(v, a)
            curvature = _absolute_bound(cross) / lo**1.5
            numerator = poly.polysub(poly.polymul(_cross(v, j), _dot(v, v)),
                                     3 * poly.polymul(cross, _dot(v, a)))
            rate = _absolute_bound(numerator) / lo**2.5
            max_acc = min(vehicle.max_acceleration, -vehicle.input_lower[0], vehicle.input_upper[0])
            max_steer = min(vehicle.max_steering, -vehicle.state_lower[4], vehicle.state_upper[4])
            max_rate = min(vehicle.max_steering_rate, -vehicle.input_lower[1], vehicle.input_upper[1])
            heading = np.arctan(_absolute_bound(v[1]) / _bounds(v[0])[0])
            if (hi > min(vehicle.max_speed, vehicle.state_upper[3])**2
                    or _bounds(_dot(a, a))[1] > max_acc**2
                    or np.arctan(vehicle.wheelbase * curvature) > max_steer
                    or vehicle.wheelbase * rate > max_rate
                    or heading > min(-vehicle.state_lower[2], vehicle.state_upper[2])):
                reasons.append("dynamic_limits")
        self.reasons = sorted(set(reasons))
        self.dense = curve(np.linspace(0, times[-1], data.horizon * settings.clearance_substeps + 1))
        self.radius = vehicle.footprint_radius
        self.guard = vehicle.integration_margin
        self.interval_travel = np.repeat(self.speed_upper, settings.clearance_substeps) * data.dt / settings.clearance_substeps

    def clearance(self, scene: LocalScene) -> tuple[float, float]:
        """Lower/upper bounds on signed minimum clearance in metres.

        Component signed distance is 1-Lipschitz; the closest sampled endpoint
        is at most half the bounded interval arc length away. A negative upper
        bound witnesses actual footprint overlap (not merely a conservative bound).
        """
        values = forbidden_distance(self.dense, scene) - self.radius
        lower = np.min(np.minimum(values[:-1], values[1:]) - self.interval_travel / 2) - self.guard
        upper = np.min(values) + self.guard
        return float(lower), float(upper)


def run_generated_path_validation(path: np.ndarray, scene: LocalScene, config: LocalDatasetConfig,
                                  settings: SafetySettings) -> tuple[PathDiagnostics | None, dict]:
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            diagnostics = PathDiagnostics(path, scene, config, settings)
            lower, upper = diagnostics.clearance(scene)
    except FloatingPointError:
        return None, {"label": "unavailable", "dynamic_feasible": False,
                      "failure_types": ["numerical_validation_failure"]}
    label = "safe" if lower >= 0 else "unsafe" if upper < 0 else "indeterminate"
    return diagnostics, {"label": label, "clearance_lower_m": lower, "clearance_upper_m": upper,
                         "dynamic_feasible": not diagnostics.reasons,
                         "failure_types": diagnostics.reasons + ([] if label == "safe" else [label])}
