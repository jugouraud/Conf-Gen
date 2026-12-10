"""Sample multimodal endpoint-anchored smooth polynomial reference paths."""

from collections import Counter

import numpy as np
from numpy.polynomial import Polynomial

from backend.src.trajectory_flow.generate_local_scenes import Grid, LocalScene, wide_road_shape
from backend.src.trajectory_flow.validate_local_reference import (
    run_reference_validation,
)


def nominal_lateral(goal_y: float, bend: float,
                    u: float | np.ndarray | Polynomial, *,
                    cubic: float = 0.) -> float | np.ndarray | Polynomial:
    """Endpoint-anchored bend and cubic displacements (metres).

    Both the ramped quadratic and cubic have zero initial first and second derivatives.
    """
    smooth = 10*u**3 - 15*u**4 + 6*u**5
    ramp = 3*u**3 - 3*u**4 + u**5
    return (goal_y - bend - cubic)*smooth + bend*ramp + cubic*u**3


def build_reference_spline(scene: LocalScene, duration: float, amplitude: float,
                           speed_shape: float, skew: float, *,
                           bend: float = 0., cubic: float = 0.) -> tuple[Polynomial, Polynomial]:
    """Exact initial velocity/zero steering and final goal, in physical seconds.

    A quintic lateral baseline plus a smooth interior deviation; the latter
    vanishes with its first two derivatives at both endpoints. Longitudinal
    speed varies through an independent endpoint-preserving polynomial.
    """
    u = Polynomial([0., 1.])
    x = scene.speed * duration * u + (scene.goal[0] - scene.speed * duration) * u**2
    x += speed_shape * 16 * u**2 * (1-u)**2
    y = nominal_lateral(scene.goal[1], bend, u, cubic=cubic)
    y += amplitude * 64*u**3*(1-u)**3 * (1 + skew*(2*u-1))
    return x, y


def run_local_reference_sampling(scene: LocalScene, rng: np.random.Generator,
                                 settings, vehicle, *, grid: Grid | None = None) -> tuple[list[dict], Counter]:
    """Sample physically validated references under the configured policy.

    Efficient mode prefers zero detour, then searches increasing deviations.
    Wide-detour mode deliberately samples large preferred-side deviations on
    obstacle scenes; clear scenes remain direct controls.
    """
    accepted, rejected = [], Counter()
    duration = settings.horizon * settings.dt
    quota = settings.references_per_scene
    bend = cubic = 0.
    if settings.experiment_mode == "wide_detour" and settings.curvature != (0., 0.):
        _, _, curvature, sweep = wide_road_shape(scene.polygon)
        bend = .5*curvature*scene.goal[0]**2
        cubic = sweep*scene.goal[0]**2/3

    def candidate(amplitude: float, speed_shape: float, skew: float) -> dict | None:
        path = build_reference_spline(scene, duration, amplitude, speed_shape, skew, bend=bend, cubic=cubic)
        info, states = run_reference_validation(scene, path, settings, vehicle, grid=grid)
        if states is None:
            rejected[info["reason"]] += 1
            return None
        return {"states": states,
                "coefficients": np.stack([np.pad(p.coef, (0, 8-len(p.coef))) for p in path]),
                "deviation_side": int(np.sign(amplitude)), "amplitude_m": float(amplitude), **info}

    def retain(row: dict) -> None:
        if len(accepted) == quota:
            rejected["not_selected"] += 1
        elif any(np.max(np.linalg.norm(row["states"][:, :2] - other["states"][:, :2], axis=1))
                 < settings.minimum_path_difference for other in accepted):
            rejected["duplicate_path"] += 1
        else:
            accepted.append(row)

    budget = settings.candidates_per_side
    if settings.experiment_mode == "wide_detour" and scene.scenario == "detour":
        for _ in range(budget):
            amplitude = scene.preferred_side * rng.uniform(*settings.lateral_deviation)
            speed_shape = rng.uniform(-settings.speed_variation, settings.speed_variation)
            row = candidate(amplitude, speed_shape, 0.)
            if row is not None:
                retain(row)
                if len(accepted) == quota:
                    break
        # No smaller/other-side fallback; the caller rejects incomplete scenes.
        return accepted, rejected

    # Test the nominal speed profile first. Additional direct references vary
    # longitudinal timing, not the detour amplitude.
    speed_offset = settings.speed_variation * rng.choice((-1, 1))
    direct_budget = max(quota, budget) if speed_offset else 1
    for i in range(direct_budget):
        speed_shape = ((0., speed_offset, -speed_offset)[i] if i < 3 else
                       rng.uniform(-settings.speed_variation, settings.speed_variation))
        row = candidate(0., speed_shape, 0.)
        if row is not None:
            retain(row)
            if len(accepted) == quota:
                break
    if accepted or settings.experiment_mode == "wide_detour":
        # Never invent a detour merely to fill a diversity quota. The dataset
        # orchestrator rejects an incomplete scene and samples a fresh one.
        return accepted, rejected

    # Search both sides at each increasing amplitude. The existing lower
    # deviation setting is a search breakpoint, not a mandatory detour size.
    low, high = settings.lateral_deviation
    small = budget // 2
    amplitudes = np.r_[np.linspace(0., low, small + 1)[1:],
                       np.linspace(low, high, budget - small + 1)[1:]]
    # Within the same search tier, prefer shorter paths, then lower sampled
    # steering effort and steering-rate effort. No global optimum is claimed.
    def efficiency(row: dict) -> tuple[float, float, float]:
        states = row["states"]
        return (float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()),
                float(np.mean(states[:, 4] ** 2)),
                float(np.mean((np.diff(states[:, 4]) / settings.dt) ** 2)))

    for amplitude in amplitudes:
        speed_shape = rng.uniform(-settings.speed_variation, settings.speed_variation)
        skew = rng.uniform(-0.6, 0.6)
        options = [row for side in (scene.preferred_side, -scene.preferred_side)
                   if (row := candidate(side * amplitude, speed_shape, skew)) is not None]
        for row in sorted(options, key=efficiency):
            retain(row)
        if len(accepted) == quota:
            break
    return accepted, rejected
