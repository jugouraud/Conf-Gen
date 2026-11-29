"""Timing and scoring shared by procedural generation and exported targets."""

import numpy as np

from backend.src.expert.config import ExpertConfig
from backend.src.expert.scenes import Scene


def physical_times(scene: Scene, config: ExpertConfig) -> np.ndarray:
    return scene.start_time + np.arange(config.planner.horizon + 1) * config.planner.dt


def expert_cost(
    scene: Scene, controls: np.ndarray, states: np.ndarray, config: ExpertConfig
) -> float:
    p = config.planner
    goal_error = states[:, :2] - np.asarray(scene.goal)
    prior = (
        np.asarray(scene.initial_velocity)
        if config.vehicle.kind == "velocity_disc"
        else np.zeros(2)
    )
    differences = np.diff(np.vstack((prior, controls)), axis=0)
    return float(
        p.goal_weight * p.dt * np.sum(goal_error[1:] ** 2)
        + p.terminal_weight * np.sum(goal_error[-1] ** 2)
        + p.effort_weight * p.dt * np.sum(controls**2)
        + p.smoothness_weight / p.dt * np.sum(differences**2)
    )
