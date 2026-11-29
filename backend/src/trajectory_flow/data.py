"""Read completed expert-v1 train splits and hold out entire scenario groups."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Context
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import (
    MAX_EXPERT_TRAJECTORIES,
    MAX_JSON_BYTES,
    parse_json,
    read_record,
)
from backend.src.expert.track import TrackSpec
from backend.src.mpc.geometry import Obstacle


@dataclass(frozen=True)
class FlowExample:
    context: Context
    guidance: str
    target: np.ndarray  # (H+1, 2), physical metres
    group_id: str
    track: dict | None = None


@dataclass(frozen=True)
class PreparedTraining:
    fit: tuple[FlowExample, ...]
    validation: tuple[FlowExample, ...]
    guidance: dict[str, dict]
    dataset_id: str
    manifest_sha256: str
    fit_groups: tuple[str, ...]
    validation_groups: tuple[str, ...]
    horizon: int
    dt: float
    footprint_radius: float


@dataclass(frozen=True)
class _CompactObstacle:
    """Keep obstacle predictions numeric while preparing a large train split."""

    centers: np.ndarray
    radius: float

    def __post_init__(self) -> None:
        centers = np.array(self.centers, dtype=np.float32, copy=True)
        centers.setflags(write=False)
        object.__setattr__(self, "centers", centers)


def context_from_target(
    row: dict, horizon: int, dt: float, dataset_id: str
) -> tuple[Context, np.ndarray, dict | None]:
    """Build a validated inference context from any reserved expert target."""
    if row.get("schema") != "expert-target-v1" or row.get("dataset_id") != dataset_id or (
        row.get("validation", {}).get("valid") is not True
    ):
        raise ValueError("Not a validated expert target in the selected dataset")
    if row.get("vehicle", {}).get("kind") != "velocity_disc" or row["vehicle"]["output"] != "xy":
        raise ValueError("Only velocity-disc xy expert targets are supported")
    if row["planner"]["horizon"] != horizon or not np.isclose(row["planner"]["dt"], dt):
        raise ValueError("Target horizon/dt is incompatible with trained architecture")
    scene = Scene.from_record(row["observation"])
    if scene.group_id != row["group_id"] or scene.scene_id != row["scene_id"]:
        raise ValueError("Scene identity differs from expert target")
    times = scene.start_time + dt * np.arange(horizon + 1)
    if not np.allclose(np.asarray(row["timestamps"]), times, atol=1e-9, rtol=0):
        raise ValueError("Expert target physical timestamps differ from scene")
    target = np.asarray(row["y_ref_star"], dtype=np.float64)
    if target.shape != (horizon + 1, 2) or not np.isfinite(target).all() or (
        np.linalg.norm(target[0] - scene.initial_state[:2]) > 1e-5
    ):
        raise ValueError("Invalid expert reference dimensions, start or values")
    obstacles = tuple(
        Obstacle(tuple(map(tuple, obstacle.at(times))), obstacle.radius)
        for obstacle in scene.obstacles
    )
    context = Context(
        episode=scene.group_id,
        k=0,
        state=tuple(scene.initial_state),
        goal=scene.goal,
        obstacles=obstacles,
        dt=dt,
        horizon=horizon,
        compatibility=f"velocity_disc-xy-H{horizon}-dt{dt:.8g}",
        features=(*scene.initial_velocity, *scene.bounds),
    )
    return context, target, None if scene.track is None else asdict(scene.track)


def example_from_target(row: dict, horizon: int, dt: float, dataset_id: str) -> FlowExample:
    if row.get("split") != "train" or row.get("usage") != "expert_training_target":
        raise ValueError("Not a validated training target in the selected dataset")
    context, target, track = context_from_target(row, horizon, dt, dataset_id)
    guidance = row["guidance"]
    if set(guidance) != {"name", "side", "speed_scale", "obstacle_index"}:
        raise ValueError("Invalid geometric guidance schema")
    return FlowExample(context, guidance["name"], target, row["group_id"], track)


def _training_example_from_target(
    row: dict, horizon: int, dt: float, canonical_track: dict | None
) -> FlowExample:
    observation = row["observation"]
    obstacles = tuple(
        _CompactObstacle(obstacle["centers"], obstacle["radius"])
        for obstacle in observation["obstacles"]
    )
    if any(obstacle.centers.shape != (horizon + 1, 2) for obstacle in obstacles):
        raise ValueError("Invalid fixed-circuit obstacle prediction shape")
    context = Context(
        episode=observation["group_id"],
        k=0,
        state=tuple(observation["initial_state"]),
        goal=tuple(observation["goal"]),
        obstacles=obstacles,
        dt=dt,
        horizon=horizon,
        compatibility=f"velocity_disc-xy-H{horizon}-dt{dt:.8g}",
        features=(*observation["initial_velocity"], *observation["bounds"]),
    )
    return FlowExample(
        context,
        row["guidance"]["name"],
        np.asarray(row["y_ref_star"], dtype=np.float32),
        row["group_id"],
        canonical_track,
    )


def split_training_groups(
    examples: list[FlowExample], seed: int, fraction: float
) -> tuple[tuple[FlowExample, ...], tuple[FlowExample, ...]]:
    """Split only the expert train partition, never reserved reference/test groups."""
    if not 0 < fraction < 0.5:
        raise ValueError("validation_fraction must be in (0, 0.5)")
    groups = sorted({row.group_id for row in examples})
    if len(groups) < 2:
        raise ValueError("At least two independent training groups are required")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    count = max(1, min(len(groups) - 1, round(fraction * len(groups))))
    validation_ids = set(groups[:count])
    fit = tuple(row for row in examples if row.group_id not in validation_ids)
    validation = tuple(row for row in examples if row.group_id in validation_ids)
    if not fit or not validation or {r.group_id for r in fit} & {
        r.group_id for r in validation
    }:
        raise ValueError("Invalid independent episode separation")
    return fit, validation


def run_training_preparation(
    dataset: Path, *, seed: int, validation_fraction: float,
) -> PreparedTraining:
    """Stream one completed fused train split without loading its large manifest."""
    if not (dataset / "status.json").is_file():
        raise ValueError("Training requires a completed fused expert dataset")
    summary_path = dataset / "summary.json"
    status = read_record(dataset / "status.json")
    summary = read_record(summary_path)
    if (
        status.get("state") != "complete"
        or summary.get("status") != "complete"
        or status.get("dataset_id") != summary.get("dataset_id")
        or status.get("summary_sha256") != calculate_file_sha256(summary_path)
    ):
        raise ValueError("Training requires a completed, unchanged expert dataset")
    manifest_sha256 = calculate_file_sha256(dataset / "frozen.json")
    if summary.get("artifacts", {}).get("frozen.json") != manifest_sha256:
        raise ValueError("Frozen expert manifest differs from the completed summary")
    normalization_path = dataset / "normalization.json"
    if summary["artifacts"].get("normalization.json") != calculate_file_sha256(normalization_path):
        raise ValueError("Training normalization differs from the completed summary")
    normalization = read_record(normalization_path)
    if normalization.get("fit_split") != "train":
        raise ValueError("Training normalization contains a different split")
    expected = summary["metrics"]["split_targets"]["train"]
    if type(expected) is not int or not 1 <= expected <= MAX_EXPERT_TRAJECTORIES:
        raise ValueError("Invalid training target count")
    if len(normalization["target_ids"]) != expected:
        raise ValueError("Training normalization target count differs from summary")

    examples: list[FlowExample] = []
    target_ids: set[str] = set()
    guidance: dict[str, dict] = {}
    first_vehicle = first_planner = first_track = None
    canonical_track = None
    horizon = dt = footprint_radius = None
    split_path = dataset / "splits" / "train.jsonl"
    with split_path.open("rb") as stream:
        while line := stream.readline(MAX_JSON_BYTES + 1):
            if len(line) > MAX_JSON_BYTES or len(examples) >= expected:
                raise ValueError("Training split exceeds its completed target count")
            row = parse_json(line)
            if not isinstance(row, dict) or (
                row.get("schema") != "expert-target-v1"
                or row.get("dataset_id") != summary["dataset_id"]
                or row.get("split") != "train"
                or row.get("usage") != "expert_training_target"
                or row.get("validation", {}).get("valid") is not True
            ):
                raise ValueError("Training split contains a non-training or unsafe target")
            target_id = row.get("target_id")
            if not isinstance(target_id, str) or target_id in target_ids:
                raise ValueError("Duplicate or invalid expert target ID")
            target_ids.add(target_id)
            observation = row["observation"]
            if (
                row["group_id"] != observation["group_id"]
                or row["scene_id"] != observation["scene_id"]
            ):
                raise ValueError("Training target scene identity differs from observation")
            vehicle, planner = row["vehicle"], row["planner"]
            if first_vehicle is None:
                if vehicle["kind"] != "velocity_disc" or vehicle["output"] != "xy":
                    raise ValueError("Only velocity-disc xy targets can train this model")
                first_vehicle, first_planner = vehicle, planner
                horizon, dt = planner["horizon"], planner["dt"]
                footprint_radius = vehicle["footprint_radius"]
                first_track = observation.get("track")
                canonical_track = None if first_track is None else asdict(TrackSpec(**first_track))
            elif (
                vehicle != first_vehicle or planner != first_planner
                or observation.get("track") != first_track
            ):
                raise ValueError("Training split mixes vehicle, planner or track contracts")
            label = row["guidance"]
            if set(label) != {"name", "side", "speed_scale", "obstacle_index"}:
                raise ValueError("Invalid guidance schema")
            semantics = {
                key: label[key] for key in ("side", "speed_scale", "obstacle_index")
            }
            if label["name"] in guidance and guidance[label["name"]] != semantics:
                raise ValueError("Training guidance meaning changed within the split")
            guidance[label["name"]] = semantics
            target = np.asarray(row["y_ref_star"], dtype=np.float32)
            if target.shape != (horizon + 1, 2) or not np.isfinite(target).all():
                raise ValueError("Invalid training target shape or values")
            fixed_predictions = all(
                len(obstacle["centers"]) == horizon + 1
                for obstacle in observation["obstacles"]
            )
            if not fixed_predictions and canonical_track is not None:
                raise ValueError("Invalid fixed-circuit obstacle prediction shape")
            examples.append(
                _training_example_from_target(row, horizon, dt, canonical_track)
                if fixed_predictions else
                example_from_target(row, horizon, dt, summary["dataset_id"])
            )
            if len(examples) % 5000 == 0:
                print(f"Prepared {len(examples):,}/{expected:,} training targets", flush=True)
    if len(examples) != expected:
        raise ValueError("Training split target count differs from completed summary")
    if target_ids != set(normalization["target_ids"]) or {
        row.group_id for row in examples
    } != set(normalization["groups"]):
        raise ValueError("Training target or scenario groups differ from frozen train ownership")
    fit, validation = split_training_groups(examples, seed, validation_fraction)
    fitted_guidance = {row.guidance for row in fit}
    if not {row.guidance for row in validation}.issubset(fitted_guidance):
        raise ValueError("Validation guidance has no fitted training examples")
    return PreparedTraining(
        fit, validation, guidance, summary["dataset_id"], manifest_sha256,
        tuple(sorted({row.group_id for row in fit})),
        tuple(sorted({row.group_id for row in validation})),
        horizon, dt, footprint_radius,
    )
