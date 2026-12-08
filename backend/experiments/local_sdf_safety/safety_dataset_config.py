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
    max_total_candidates: int = 300000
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
    minimum_cross_clearance_m: float = 0.0
    minimum_trajectory_separation_m: float = 0.0
    minimum_safe_detour_m: float = 0.0
    reference_validation_seeds: int = 0
    reference_min_success_rate: float = 0.9
    reference_pair_order: str = "nearest"

    @property
    def reference_attempt_budget(self) -> int:
        return self.candidate_budget + 2 * self.reference_validation_seeds

    @property
    def paired_test_reserve(self) -> int:
        if self.reference_validation_seeds:
            return self.paired_test_pairs * self.pair_attempts_per_target * self.candidate_budget
        return self.candidate_budget

    def __post_init__(self):
        for name, lo, hi in (
            ("seed", 0, 2**32-1), ("reference_pairs", 1, 100000),
            ("paired_test_pairs", 1, 100000), ("calibration_scenes", 1, 100000),
            ("generalization_scenes", 1, 100000), ("seeds_per_scene", 2, 32),
            ("pair_attempts_per_target", 1, 1000), ("candidate_budget", 3, 512),
            ("max_total_candidates", 1, 10000000),
            ("reference_validation_seeds", 0, 64),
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
        for name in ("minimum_cross_clearance_m", "minimum_trajectory_separation_m", "minimum_safe_detour_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if self.solver not in {"euler", "heun"} or self.candidate_budget < 1 + 2*self.coarse_directions:
            raise ValueError("Candidate budget must cover base and coarse directions")
        rate = self.reference_min_success_rate
        if (self.reference_validation_seeds == 1 or isinstance(rate, bool)
                or not isinstance(rate, (int, float)) or not np.isfinite(rate)
                or not 0.5 < rate <= 1):
            raise ValueError("Invalid reference seed validation settings")
        if self.reference_pair_order not in {"nearest", "mixed"}:
            raise ValueError("Invalid reference pair order")
        if ((self.calibration_scenes + self.generalization_scenes) * self.seeds_per_scene
                + self.reference_attempt_budget + self.paired_test_reserve > self.max_total_candidates):
            raise ValueError("Candidate budget cannot cover representative scenes and both paired splits")
        if max(self.position_range, self.radius_range) > 5:
            raise ValueError("Perturbations must be local (at most 5 m)")
