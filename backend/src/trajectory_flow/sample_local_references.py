"""Sample multimodal endpoint-anchored smooth polynomial reference paths."""

from collections import Counter

import numpy as np
from numpy.polynomial import Polynomial

from backend.src.trajectory_flow.generate_local_scenes import Grid, LocalScene
from backend.src.trajectory_flow.validate_local_reference import run_reference_validation


def build_reference_spline(scene: LocalScene, duration: float, amplitude: float,
                           speed_shape: float, skew: float) -> tuple[Polynomial, Polynomial]:
    """Exact initial velocity/zero steering and final goal, in physical seconds.

    A quintic lateral baseline plus a smooth interior deviation; the latter
    vanishes with its first two derivatives at both endpoints. Longitudinal
    speed varies through an independent endpoint-preserving polynomial.
    """
    u = Polynomial([0., 1.])
    x = scene.speed * duration * u + (scene.goal[0] - scene.speed * duration) * u**2
    x += speed_shape * 16 * u**2 * (1-u)**2
    smooth = 10*u**3 - 15*u**4 + 6*u**5
    y = scene.goal[1] * smooth + amplitude * 64*u**3*(1-u)**3 * (1 + skew*(2*u-1))
    return x, y


def run_local_reference_sampling(scene: LocalScene, rng: np.random.Generator,
                                 settings, vehicle, *, grid: Grid | None = None) -> tuple[list[dict], Counter]:
    """Balanced attempt budget by deviation sign; retain distinct feasible paths."""
    accepted, rejected = [], Counter()
    duration = settings.horizon * settings.dt
    def attempt(side: int) -> bool:
        # Clear scenes have no reason to introduce a lateral detour. Their
        # nominal references should remain straight from start to goal.
        amplitude = 0.0 if scene.scenario == "clear" else side * rng.uniform(*settings.lateral_deviation)
        if scene.scenario == "passage":
            amplitude *= 0.45
        path = build_reference_spline(scene, duration, amplitude,
                                      rng.uniform(-settings.speed_variation, settings.speed_variation),
                                      rng.uniform(-0.6, 0.6))
        info, states = run_reference_validation(scene, path, settings, vehicle, grid=grid)
        if states is None:
            rejected[info["reason"]] += 1
            return False
        if any(np.max(np.linalg.norm(states[:, :2] - row["states"][:, :2], axis=1))
               < settings.minimum_path_difference for row in accepted):
            rejected["duplicate_path"] += 1
            return False
        accepted.append({"states": states,
                         "coefficients": np.stack([np.pad(p.coef, (0, 8-len(p.coef))) for p in path]),
                         "deviation_side": side, "amplitude_m": float(amplitude), **info})
        return True

    for side in (scene.preferred_side, -scene.preferred_side):
        found = 0
        for _ in range(settings.candidates_per_side):
            if found == settings.references_per_scene // 2:
                break
            found += int(attempt(side))
    # Some scenes allow only one side. Retain the true side, with distinct
    # speed/clearance alternatives. Mirroring balances the exported cohort.
    if len(accepted) < settings.references_per_scene:
        sides = tuple(dict.fromkeys(row["deviation_side"] for row in accepted)) or (scene.preferred_side, -scene.preferred_side)
        for _ in range(settings.candidates_per_side):
            if len(accepted) == settings.references_per_scene:
                break
            attempt(int(rng.choice(sides)))
    return accepted, rejected
