"""Frozen settings for the local-SDF nominal training dataset."""

from dataclasses import dataclass, field

import numpy as np

from backend.src.expert.config import VehicleSettings
from backend.src.trajectory_flow.generate_local_scenes import SCENARIOS, Grid

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class DatasetSettings:
    seed: int = 20261204
    horizon: int = 32
    dt: float = 0.25
    train_groups_per_scenario: int = 25
    validation_groups_per_scenario: int = 5
    test_groups_per_scenario: int = 5
    references_per_scene: int = 2
    candidates_per_side: int = 24
    scene_attempts: int = 80
    goal_distance: tuple[float, float] = (7., 9.)
    curvature: tuple[float, float] = (0.02, 0.055)
    track_width: tuple[float, float] = (3.5, 5.0)
    width_variation: float = 0.25
    start_offset: float = 0.30
    heading_offset: float = 0.10
    goal_offset: float = 0.25
    initial_speed: tuple[float, float] = (0.85, 1.10)
    obstacle_radius: tuple[float, float] = (0.30, 0.55)
    detour_radius_scale: float = 1.25
    extra_obstacles: int = 2
    lateral_deviation: tuple[float, float] = (0.75, 1.65)
    speed_variation: float = 0.35
    minimum_speed: float = 0.10
    clearance: float = 0.12
    minimum_progress: float = 5.0
    minimum_path_difference: float = 0.15
    experiment_mode: str = "efficient"
    include_nonblocking: bool = False
    include_s_bends: bool = False
    max_turn_angle_deg: float = 0.  # opt-in peak road tangent deflection

    def __post_init__(self) -> None:
        if type(self.include_nonblocking) is not bool or (
                self.include_nonblocking and self.experiment_mode != "wide_detour"):
            raise ValueError("Non-blocking obstacles require wide-detour geometry")
        if type(self.include_s_bends) is not bool or (
                self.include_s_bends and self.experiment_mode != "wide_detour"):
            raise ValueError("S-bends require curved wide-detour geometry")
        if self.experiment_mode not in ("efficient", "wide_detour"):
            raise ValueError("Unknown local scene/reference policy")
        for name, low, high in (
            ("seed", 0, 2**32-1), ("horizon", 4, 128),
            ("train_groups_per_scenario", 1, 50000),
            ("validation_groups_per_scenario", 1, 50000),
            ("test_groups_per_scenario", 1, 50000),
            ("references_per_scene", 2, 16), ("candidates_per_side", 1, 256),
            ("scene_attempts", 1, 1000), ("extra_obstacles", 0, 16),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Invalid {name}")
        if self.references_per_scene % 2 or self.candidates_per_side < self.references_per_scene // 2:
            raise ValueError("Use an even reference count and adequate candidate budget")
        for name in ("goal_distance", "curvature", "track_width", "initial_speed",
                     "obstacle_radius", "lateral_deviation"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != (2,) or not np.isfinite(values).all() or values[0] < 0 or values[1] < values[0]:
                raise ValueError(f"Invalid {name}")
            if name != "curvature" and values[0] <= 0:
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, tuple(values.tolist()))
        for name in ("dt", "width_variation", "start_offset", "heading_offset", "goal_offset",
                     "detour_radius_scale", "speed_variation", "minimum_speed", "clearance",
                     "minimum_progress", "minimum_path_difference"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if not 0 < self.dt <= 2 or not 0 < self.minimum_speed < self.initial_speed[0] or self.detour_radius_scale < 1:
            raise ValueError("Invalid time grid, forward speed or detour radius")
        if self.heading_offset >= np.pi/4 or self.width_variation * 2 >= self.track_width[0]:
            raise ValueError("Invalid heading or width variation")
        if not self.minimum_path_difference > 0 or self.minimum_progress > self.goal_distance[1]:
            raise ValueError("Invalid diversity/progress constraint")
        if self.include_s_bends and self.curvature == (0., 0.):
            raise ValueError("S-bends require a positive bend range")
        angle = self.max_turn_angle_deg
        if (isinstance(angle, bool) or not isinstance(angle, (int, float))
                or not np.isfinite(angle) or not 0 <= angle <= 45
                or (angle and (not self.include_s_bends or angle < np.degrees(
                    np.arctan(self.curvature[1]*self.goal_distance[1]))))):
            raise ValueError("Turn-angle extension requires S-bends and a cap from the old maximum to 45 degrees")
        if self.experiment_mode == "wide_detour" and (
                self.curvature[1] > 0.03 or self.width_variation != 0
                or self.heading_offset != 0
                or self.extra_obstacles != 0 or self.detour_radius_scale != 1
                or self.candidates_per_side < self.references_per_scene):
            raise ValueError("Wide-detour mode requires gentle bends (<= 0.03 / m), zero heading offset, "
                             "constant width and adequate single-obstacle candidates")
        if self.experiment_mode == "wide_detour" and max(self.start_offset, self.goal_offset) > (
                self.track_width[0] / 2 - 0.25 - self.clearance):
            raise ValueError("Wide-detour endpoint offsets exceed usable road half-width")

        if self.include_nonblocking and (max(self.start_offset, self.goal_offset) + 2*self.obstacle_radius[1]
                + 0.25 + self.clearance + 0.15 >= self.track_width[0]/2):
            raise ValueError("Road too narrow for non-blocking obstacle clearance")

    @property
    def scenarios(self) -> tuple[str, ...]:
        if self.experiment_mode == "wide_detour":
            return ("clear", "detour", "nonblocking") if self.include_nonblocking else ("clear", "detour")
        return SCENARIOS

    def groups(self, split: str) -> int:
        if split not in SPLITS:
            raise ValueError("Unknown split")
        return getattr(self, split + "_groups_per_scenario")


@dataclass(frozen=True)
class LocalDatasetConfig:
    dataset: DatasetSettings = field(default_factory=DatasetSettings)
    grid: Grid = field(default_factory=Grid)
    vehicle: VehicleSettings = field(default_factory=lambda: VehicleSettings(
        kind="bicycle", footprint_radius=0.25, wheelbase=0.5,
        max_speed=2.5, max_acceleration=2.5, max_steering=0.55,
        max_steering_rate=1.2, state_lower=(-30., -20., -np.pi, 0., -0.55),
        state_upper=(30., 20., np.pi, 2.5, 0.55), input_lower=(-2.5, -1.2),
        input_upper=(2.5, 1.2), substeps=4,
    ))

    def __post_init__(self) -> None:
        if self.vehicle.kind != "bicycle" or self.vehicle.output != "xy":
            raise ValueError("Local SDF dataset uses bicycle states and XY model targets")
        if (not np.isclose(self.grid.y_min, -self.grid.y_max, rtol=0, atol=1e-9)
                or not np.isclose(self.vehicle.state_lower[1], -self.vehicle.state_upper[1], rtol=0, atol=1e-9)):
            raise ValueError("Mirrored augmentation requires symmetric lateral grid and vehicle bounds")
        if self.dataset.include_nonblocking and self.vehicle.footprint_radius != 0.25:
            raise ValueError("Non-blocking geometry assumes a 0.25 m footprint")
        if self.dataset.initial_speed[1] >= self.vehicle.max_speed:
            raise ValueError("Initial speed distribution exceeds vehicle speed limit")
        if self.dataset.obstacle_radius[0] < self.grid.resolution / np.sqrt(2):
            raise ValueError("Obstacle radius too small for configured raster resolution")
        if self.dataset.horizon * self.dataset.dt * self.vehicle.max_speed < self.dataset.minimum_progress:
            raise ValueError("Progress cannot be achieved in the prediction horizon")

    @classmethod
    def from_record(cls, record: dict) -> "LocalDatasetConfig":
        if set(record) != {"dataset", "grid", "vehicle"}:
            raise ValueError("Expected dataset, grid and vehicle sections")
        return cls(DatasetSettings(**record["dataset"]), Grid(**record["grid"]),
                   VehicleSettings(**record["vehicle"]))
