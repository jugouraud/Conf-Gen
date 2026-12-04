"""Bounded safety-cohort budgets, separate from the nominal generator config."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SafetySettings:
    seed: int = 20261205
    reference_pairs: int = 60
    paired_test_pairs: int = 30
    calibration_scenes: int = 80
    generalization_scenes: int = 80
    seeds_per_scene: int = 3
    pair_attempts_per_target: int = 12
    candidate_budget: int = 25
    max_total_candidates: int = 30000
    coarse_directions: int = 5
    refinement_rounds: int = 3
    position_range: float = 0.50
    radius_range: float = 0.20
    safe_margin: float = 0.12
    unsafe_margin: float = 0.05
    compatibility_improvement: float = 0.05
    minimum_radius: float = 0.18
    position_tolerance: float = 0.02
    velocity_tolerance: float = 0.30
    steering_tolerance: float = 0.15
    clearance_substeps: int = 8
    solver: str = "heun"
    steps: int = 32
    threads: int = 2

    def __post_init__(self):
        for name, lo, hi in (
            ("seed", 0, 2**32-1), ("reference_pairs", 1, 100000),
            ("paired_test_pairs", 1, 100000), ("calibration_scenes", 1, 100000),
            ("generalization_scenes", 1, 100000), ("seeds_per_scene", 2, 32),
            ("pair_attempts_per_target", 1, 1000), ("candidate_budget", 3, 512),
            ("max_total_candidates", 1, 10000000),
            ("coarse_directions", 1, 32), ("refinement_rounds", 0, 16),
            ("clearance_substeps", 2, 64), ("steps", 1, 10000), ("threads", 1, 32),
        ):
            if type(getattr(self, name)) is not int or not lo <= getattr(self, name) <= hi:
                raise ValueError(f"Invalid {name}")
        for name in ("position_range", "radius_range", "safe_margin", "unsafe_margin",
                     "compatibility_improvement", "minimum_radius", "position_tolerance",
                     "velocity_tolerance", "steering_tolerance"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {name}")
        if self.solver not in {"euler", "heun"} or self.candidate_budget < 1 + 2*self.coarse_directions:
            raise ValueError("Candidate budget must cover base and coarse directions")
        worst_case = ((self.reference_pairs + self.paired_test_pairs) * self.pair_attempts_per_target * self.candidate_budget
                      + (self.calibration_scenes + self.generalization_scenes) * self.seeds_per_scene)
        if worst_case > self.max_total_candidates:
            raise ValueError(f"Worst-case candidate count {worst_case} exceeds max_total_candidates")
        if max(self.position_range, self.radius_range) > 5:
            raise ValueError("Perturbations must be local (at most 5 m)")
