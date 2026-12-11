"""Procedural local road geometry, coordinate frames and raster SDFs (metres)."""

import hashlib
from dataclasses import dataclass
from math import cos, sin

import numpy as np
from scipy.ndimage import distance_transform_edt

SCENARIOS = ("clear", "passage", "asymmetric", "detour")


@dataclass(frozen=True)
class EgoFrame:
    origin: tuple[float, float]
    heading: float

    @property
    def rotation(self) -> np.ndarray:
        c, s = cos(self.heading), sin(self.heading)
        return np.array([[c, -s], [s, c]])

    def to_local(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points) - self.origin) @ self.rotation

    def to_world(self, points: np.ndarray) -> np.ndarray:
        return np.asarray(points) @ self.rotation.T + self.origin

    def states_to_local(self, states: np.ndarray) -> np.ndarray:
        result = np.array(states, dtype=float, copy=True)
        result[..., :2] = self.to_local(result[..., :2])
        result[..., 2] = np.arctan2(np.sin(result[..., 2] - self.heading),
                                    np.cos(result[..., 2] - self.heading))
        return result

    def states_to_world(self, states: np.ndarray) -> np.ndarray:
        result = np.array(states, dtype=float, copy=True)
        result[..., :2] = self.to_world(result[..., :2])
        result[..., 2] = np.arctan2(np.sin(result[..., 2] + self.heading),
                                    np.cos(result[..., 2] + self.heading))
        return result


@dataclass(frozen=True)
class Grid:
    x_min: float = -3.0
    y_min: float = -6.0
    resolution: float = 0.25
    rows: int = 49
    cols: int = 65
    clip: float = 4.0

    def __post_init__(self) -> None:
        if (not np.isfinite([self.x_min, self.y_min, self.resolution, self.clip]).all()
                or self.resolution <= 0 or self.clip <= 0
                or type(self.rows) is not int or type(self.cols) is not int
                or not 3 <= self.rows <= 256 or not 3 <= self.cols <= 256):
            raise ValueError("Invalid fixed SDF grid")
        if not (self.x_min <= 0 <= self.x_max and self.y_min <= 0 <= self.y_max):
            raise ValueError("Grid must contain vehicle origin")

    @property
    def x_max(self) -> float:
        return self.x_min + (self.cols - 1) * self.resolution

    @property
    def y_max(self) -> float:
        return self.y_min + (self.rows - 1) * self.resolution

    def points(self) -> np.ndarray:
        x = self.x_min + np.arange(self.cols) * self.resolution
        y = self.y_min + np.arange(self.rows) * self.resolution
        return np.stack(np.meshgrid(x, y), axis=-1)


@dataclass(frozen=True)
class LocalScene:
    frame: EgoFrame
    polygon: np.ndarray  # closed implicitly; ego-frame track interior
    circles: np.ndarray  # (M,3), x,y,radius in ego frame
    goal: np.ndarray
    speed: float
    scenario: str
    geometry_id: str
    preferred_side: int  # sampling metadata, never model conditioning


def road_displacement(x, length: float, curvature: float, sweep: float = 0.):
    """Vertical centreline displacement: k*x²/2 + q*x³/(3*length), metres."""
    return .5*curvature*x**2 + sweep*x**3/(3*length)


def wide_road_shape(polygon: np.ndarray) -> tuple[float, float, float, float]:
    """Generated wide-detour road: offset, vertical width, k and q (1/m).

    Zero heading offset and paired x nodes hold also after reflection.
    The nominal segment ends two metres before the final polygon node.
    """
    if polygon.shape != (130, 2):
        raise ValueError("Expected generated wide-detour road polygon")
    lower, upper = polygon[:65], polygon[65:][::-1]
    if not np.allclose(lower[:, 0], upper[:, 0], rtol=0, atol=1e-8):
        raise ValueError("Wide-detour edges must share longitudinal coordinates")
    center = (lower + upper) / 2
    x = center[:, 0]
    length = float(x[-1] - 2.)
    if not np.isfinite(center).all() or length <= 0:
        raise ValueError("Invalid wide-detour centreline")
    design = np.column_stack((np.ones_like(x), x**2/2, x**3/(3*length)))
    offset, curvature, sweep = np.linalg.lstsq(design, center[:, 1], rcond=None)[0]
    curvature = 0. if abs(curvature) < 1e-12 else float(curvature)
    sweep = 0. if abs(sweep) < 1e-12 else float(sweep)
    width = float(abs(upper[0, 1] - lower[0, 1]))
    return float(offset), width, curvature, sweep


def wide_road_profile(polygon: np.ndarray) -> tuple[float, float, float]:
    """Compatibility view for straight/parabolic roads."""
    offset, width, curvature, sweep = wide_road_shape(polygon)
    if sweep != 0.:
        raise ValueError("S-bends require wide_road_shape")
    return offset, width, curvature


def signed_track_distance(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Exact signed Euclidean distance to a simple polygon; positive inside."""
    original = np.asarray(points, dtype=float)
    p = original.reshape(-1, 2)
    a, b = polygon, np.roll(polygon, -1, axis=0)
    d = b - a
    # Bound the intermediate point-by-edge arrays even for a maximum-sized grid.
    result = np.empty(len(p), dtype=np.float64)
    denominator = np.where(d[:, 1] == 0, 1.0, d[:, 1])
    lengths2 = np.sum(d * d, axis=-1)
    for start in range(0, len(p), 4096):
        points_block = p[start:start + 4096]
        q = points_block[:, None, :] - a
        fraction = (np.sum(q * d, axis=-1) / lengths2).clip(0, 1)
        distance = np.linalg.norm(q - fraction[..., None] * d, axis=-1).min(axis=1)
        x, y = points_block[:, 0, None], points_block[:, 1, None]
        crossing = (a[:, 1] > y) != (b[:, 1] > y)
        crossing &= x < a[:, 0] + (y - a[:, 1]) * d[:, 0] / denominator
        inside = crossing.sum(axis=1) % 2 == 1
        result[start:start + len(points_block)] = np.where(inside, distance, -distance)
    return result.reshape(original.shape[:-1])


def forbidden_distance(points: np.ndarray, scene: LocalScene) -> np.ndarray:
    """Exact free-space clearance to the union; negative inside any forbidden set."""
    distance = signed_track_distance(points, scene.polygon)
    for x, y, radius in scene.circles:
        distance = np.minimum(distance, np.linalg.norm(points - [x, y], axis=-1) - radius)
    return distance


def rasterize_sdf(scene: LocalScene, grid: Grid) -> np.ndarray:
    """Signed EDT of unified occupancy at fixed grid nodes (raster approximation)."""
    free = forbidden_distance(grid.points(), scene) > 0
    if free.all() or not free.any():
        raise ValueError("SDF grid needs both free and forbidden cells")
    outside = distance_transform_edt(free, sampling=grid.resolution)
    inside = distance_transform_edt(~free, sampling=grid.resolution)
    # Approximate boundary halfway between differently labelled grid nodes.
    signed = np.where(free, outside - grid.resolution / 2, -inside + grid.resolution / 2)
    return np.clip(signed, -grid.clip, grid.clip).astype(np.float32)


def run_local_scene_generation(rng: np.random.Generator, scenario: str, settings,
                               side: int) -> LocalScene:
    """Sample a new open road segment; one geometry belongs to one base scene."""
    if scenario not in settings.scenarios or side not in (-1, 1):
        raise ValueError("Unknown scenario or sampling side")
    wide = settings.experiment_mode == "wide_detour"
    length = rng.uniform(*settings.goal_distance)
    # The opt-in wide-detour preset includes curved clear roads as well.
    # Retain the RNG stream of historical straight clear scenes.
    curved_clear = wide and settings.curvature != (0., 0.)
    curvature = (rng.uniform(*settings.curvature)
                 if scenario != "clear" or curved_clear else 0.)
    # Straight, left/right bends and optionally left-right/right-left S-bends.
    turn = int(rng.integers(-2, 3) if settings.include_s_bends else rng.integers(-1, 2))
    if settings.max_turn_angle_deg and turn:
        # Peak |dy/dx| on [0,L]: |k|*L for a parabola, |k|*L/4 for q=-k.
        # Sample the angle, not its tangent, uniformly above the old maximum.
        factor = length / (4 if abs(turn) == 2 else 1)
        lower = np.arctan(settings.curvature[1]*factor)
        angle = rng.uniform(lower, np.deg2rad(settings.max_turn_angle_deg))
        curvature = np.tan(angle) / factor
    curvature = int(np.sign(turn)) * abs(curvature)
    sweep = -curvature if abs(turn) == 2 else 0.
    width = rng.uniform(*settings.track_width)
    taper = rng.uniform(-settings.width_variation, settings.width_variation)
    x = np.linspace(-2.0, length + 2.0, 65)
    center = road_displacement(x, length, curvature, sweep)
    half = width / 2 + taper * x / (length + 2)
    polygon = np.concatenate((np.column_stack((x, center - half)),
                              np.column_stack((x[::-1], (center + half)[::-1]))))
    # Reflection-invariant intrinsic road identity; no world pose or obstacle IDs.
    identity = [length, abs(curvature), width, taper]
    if sweep != 0.:
        identity.append(abs(sweep))  # S-bends and parabolas are distinct families.
    geometry_id = hashlib.sha256(np.asarray(identity, dtype="<f8").tobytes()).hexdigest()
    # Keep the sampled pose inside the road after the configured vehicle
    # footprint and clearance margin (the local-SDF vehicle radius is 0.25 m).
    usable_half_width = max(0.0, width / 2 - 0.25 - settings.clearance)
    start_limit = min(settings.start_offset, usable_half_width) if wide else usable_half_width
    goal_limit = min(settings.goal_offset, usable_half_width) if wide else usable_half_width
    # Zero offsets retain the aligned preset RNG stream and geometry families.
    start_y = rng.uniform(-start_limit, start_limit) if start_limit or not wide else 0.
    start = np.array([0., start_y])
    heading = rng.uniform(-settings.heading_offset, settings.heading_offset)
    goal_offset = rng.uniform(-goal_limit, goal_limit) if goal_limit or not wide else 0.
    goal = np.array([length, road_displacement(length, length, curvature, sweep) + goal_offset])
    # Canonical road -> random absolute pose -> vehicle-centred frame.
    yaw = rng.uniform(-np.pi, np.pi)
    placement = EgoFrame(tuple(rng.uniform(-100, 100, 2)), yaw)
    frame = EgoFrame(tuple(placement.to_world(start)), yaw + heading)

    def transform(points):
        return frame.to_local(placement.to_world(points))

    circles = []
    if wide and scenario == "nonblocking":
        # Place the circle outside the road-relative endpoint corridor.
        # Curved targets still require the existing continuous clearance check.
        radius = rng.uniform(*settings.obstacle_radius)
        inner = max(side * start_y, side * goal_offset) + radius + 0.25 + settings.clearance + 0.15
        outer = width / 2 - radius
        ox = length * rng.uniform(0.38, 0.62)
        circles.append((ox, road_displacement(ox, length, curvature, sweep) + side*rng.uniform(inner, outer), radius))
    elif wide and scenario == "detour":
        # Slight road-relative offset makes the preferred side observable.
        ox = length * rng.uniform(0.45, 0.55)
        circles.append((ox, road_displacement(ox, length, curvature, sweep) - side*rng.uniform(0.10, 0.25),
                        rng.uniform(*settings.obstacle_radius)))
    elif scenario != "clear":
        obstacle_x = length * rng.uniform(0.38, 0.62)
        obstacle_y = 0.5 * curvature * obstacle_x**2
        radius = rng.uniform(*settings.obstacle_radius)
        if scenario == "passage":
            # Two staggered roadside obstacles leave a constrained corridor.
            offset = width / 2 - radius * 0.65
            circles.extend([(obstacle_x, obstacle_y - offset, radius),
                            (obstacle_x + 0.25, obstacle_y + offset, radius)])
        elif scenario == "asymmetric":
            circles.append((obstacle_x, obstacle_y - side * width * 0.18, radius))
        else:
            circles.append((obstacle_x, obstacle_y, radius * settings.detour_radius_scale))
        for _ in range(int(rng.integers(0, settings.extra_obstacles + 1))):
            ox = length * rng.uniform(0.25, 0.8)
            r = rng.uniform(*settings.obstacle_radius)
            oy = 0.5 * curvature * ox**2 + rng.choice([-1, 1]) * (width / 2 - r / 2)
            circles.append((ox, oy, r))
    circles = np.asarray(circles, dtype=float).reshape(-1, 3)
    circles[:, :2] = transform(circles[:, :2])
    return LocalScene(frame, transform(polygon), circles, transform(goal),
                      float(rng.uniform(*settings.initial_speed)), scenario, geometry_id, side)
