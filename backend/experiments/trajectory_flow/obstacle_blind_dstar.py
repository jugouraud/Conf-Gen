"""Generate obstacle-blind d* baselines aligned to a frozen expert dataset."""

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import (
    MAX_DATASET_JSONL_BYTES,
    MAX_JSON_BYTES,
    dataset_lock,
    json_data,
    parse_json,
    read_record,
)
from backend.src.expert.track import track_for
from backend.src.mpc.geometry import Obstacle, minimum_clearance


class _JsonlWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.total = 0
        self.stream = path.open("wb")

    def write(self, row: dict) -> None:
        line = (
            json.dumps(json_data(row), sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        if len(line) > MAX_JSON_BYTES or self.total + len(line) > MAX_DATASET_JSONL_BYTES:
            raise ValueError("Obstacle-blind JSONL byte budget exceeded")
        self.stream.write(line)
        self.total += len(line)

    def close(self) -> None:
        self.stream.close()


def _iter_jsonl(path: Path):
    with path.open("rb") as stream:
        while line := stream.readline(MAX_JSON_BYTES + 1):
            yield parse_json(line)


def _dstar_reference(scene: Scene, horizon: int, dt: float) -> np.ndarray:
    if scene.track is None:
        raise ValueError("Obstacle-blind d* requires fixed-track scenes")
    track = track_for(scene.track)
    phase = np.linspace(0.0, 1.0, horizon + 1)
    progress = phase**3 * (10.0 + phase * (-15.0 + 6.0 * phase))
    start = np.asarray(scene.initial_state[:2], dtype=np.float64)
    goal = np.asarray(scene.goal, dtype=np.float64)
    _, offsets = track.project(np.stack((start, goal)))
    if np.max(np.abs(offsets)) <= 1e-6:
        reference = track.centerline_reference(start, goal, progress)
    else:
        reference = track.reference(start, goal, progress)
    reference[0], reference[-1] = start, goal
    return reference


def _obstacles(scene: Scene, horizon: int, dt: float) -> tuple[Obstacle, ...]:
    times = scene.start_time + dt * np.arange(horizon + 1)
    return tuple(
        Obstacle(tuple(map(tuple, obstacle.at(times))), obstacle.radius)
        for obstacle in scene.obstacles
    )


def _path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def run_obstacle_blind_dstar(dataset: Path, output: Path) -> dict:
    """Create one obstacle-blind d* path for every exported expert target."""
    if not (dataset / "frozen.json").is_file() or not (dataset / "dataset.jsonl").is_file():
        raise ValueError("Expected one complete fused expert dataset with dataset.jsonl")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Obstacle-blind output must be new or empty")
    manifest = read_record(dataset / "frozen.json")
    config = manifest["config"]
    horizon, dt = config["planner"]["horizon"], config["planner"]["dt"]
    footprint = config["vehicle"]["footprint_radius"]
    required_clearance = config["planner"]["required_clearance"]
    total_hint = len(manifest["scenes"])
    writers = {}
    temporary_paths = []
    counts = Counter()
    dstar_obstacle_clearances, dstar_track_clearances = [], []
    rms_values, dstar_lengths, expert_lengths = [], [], []
    centerline_count = 0
    processed = 0

    with dataset_lock(output):
        if any(item.name != ".writer.lock" for item in output.iterdir()):
            raise ValueError("Obstacle-blind output must be new or empty")
        (output / "splits").mkdir()
        try:
            for name in ("trajectories.jsonl", *(f"splits/{split}.jsonl" for split in (
                "train", "reference", "future_calibration", "test"
            ))):
                descriptor, name_on_disk = tempfile.mkstemp(
                    dir=output, prefix=".dstar-", suffix=".jsonl"
                )
                os.close(descriptor)
                temporary = Path(name_on_disk)
                temporary_paths.append((temporary, output / name))
                writers[name] = _JsonlWriter(temporary)

            for target in _iter_jsonl(dataset / "dataset.jsonl"):
                if target.get("dataset_id") != manifest["dataset_id"]:
                    raise ValueError("Expert target belongs to another dataset")
                scene = Scene.from_record(target["observation"])
                reference = _dstar_reference(scene, horizon, dt)
                obstacles = _obstacles(scene, horizon, dt)
                obstacle_clearance = minimum_clearance(reference, obstacles, footprint)
                track = track_for(scene.track)
                track_clearance = float(np.min(track.boundary_clearance(reference, footprint)))
                expert = np.asarray(target["y_ref_star"], dtype=np.float64)
                _, offsets = track.project(np.stack((reference[0], reference[-1])))
                endpoint_regime = "centerline" if np.max(np.abs(offsets)) <= 1e-6 else "arbitrary_endpoints"
                if endpoint_regime == "centerline":
                    centerline_count += 1
                counts[target["split"]] += 1
                dstar_obstacle_clearances.append(obstacle_clearance)
                dstar_track_clearances.append(track_clearance)
                rms_values.append(float(np.sqrt(np.mean(np.sum((reference - expert) ** 2, axis=1)))))
                dstar_lengths.append(_path_length(reference))
                expert_lengths.append(_path_length(expert))
                row = {
                    "schema": "obstacle-blind-dstar-v1",
                    "source_dataset_id": manifest["dataset_id"],
                    "source_target_id": target["target_id"],
                    "scene_id": target["scene_id"],
                    "group_id": target["group_id"],
                    "split": target["split"],
                    "guidance": target["guidance"],
                    "endpoint_regime": endpoint_regime,
                    "obstacle_blind": True,
                    "y_dstar_obstacle_blind": reference.tolist(),
                    "minimum_obstacle_clearance_m": obstacle_clearance,
                    "minimum_track_clearance_m": track_clearance,
                    "expert_reference_rms_m": rms_values[-1],
                    "dstar_path_length_m": dstar_lengths[-1],
                    "expert_path_length_m": expert_lengths[-1],
                }
                writers["trajectories.jsonl"].write(row)
                writers[f"splits/{target['split']}.jsonl"].write(row)
                processed += 1
                if processed == total_hint or processed % max(1, total_hint // 100) == 0:
                    print(
                        f"Obstacle-blind d*: {processed}/{total_hint} targets; "
                        f"dstar_collisions={sum(value < 0 for value in dstar_obstacle_clearances)}.",
                        flush=True,
                    )
            for writer in writers.values():
                writer.close()
            for temporary, destination in temporary_paths:
                temporary.replace(destination)
            temporary_paths.clear()

            metadata = {
                "schema": "obstacle-blind-dstar-metadata-v1",
                "source_dataset_id": manifest["dataset_id"],
                "source_dataset": str(dataset),
                "targets": processed,
                "algorithm": "track.reference or centerline_reference; obstacle list ignored",
                "horizon": horizon,
                "dt": dt,
                "vehicle_footprint_radius_m": footprint,
                "required_clearance_m": required_clearance,
                "endpoint_regimes": {
                    "centerline": centerline_count,
                    "arbitrary_endpoints": processed - centerline_count,
                },
                "split_targets": dict(counts),
            }
            write_json(output / "metadata.json", metadata)
            summary = {
                "schema": "obstacle-blind-dstar-summary-v1",
                "source_dataset_id": manifest["dataset_id"],
                "targets": processed,
                "split_targets": dict(counts),
                "dstar_obstacle_collision_count": sum(value < 0 for value in dstar_obstacle_clearances),
                "dstar_required_clearance_violation_count": sum(
                    value < required_clearance for value in dstar_obstacle_clearances
                ),
                "dstar_off_track_count": sum(value < 0 for value in dstar_track_clearances),
                "mean_dstar_obstacle_clearance_m": float(np.mean(dstar_obstacle_clearances)),
                "minimum_dstar_obstacle_clearance_m": min(dstar_obstacle_clearances),
                "mean_dstar_track_clearance_m": float(np.mean(dstar_track_clearances)),
                "minimum_dstar_track_clearance_m": min(dstar_track_clearances),
                "mean_expert_reference_rms_m": float(np.mean(rms_values)),
                "p95_expert_reference_rms_m": float(np.quantile(rms_values, 0.95)),
                "mean_dstar_path_length_m": float(np.mean(dstar_lengths)),
                "mean_expert_path_length_m": float(np.mean(expert_lengths)),
                "artifacts": {
                    name: calculate_file_sha256(output / name)
                    for name in (
                        "metadata.json", "trajectories.jsonl",
                        *(f"splits/{split}.jsonl" for split in (
                            "train", "reference", "future_calibration", "test"
                        )),
                    )
                },
                "limitations": [
                    "This is an obstacle-blind geometric baseline, not an obstacle-aware planner.",
                    "It is not a safety certificate and does not model closed-loop tracking.",
                ],
            }
            write_json(output / "summary.json", summary)
            return summary
        finally:
            for writer in writers.values():
                if not writer.stream.closed:
                    writer.close()
            for temporary, _ in temporary_paths:
                temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(run_obstacle_blind_dstar(args.dataset, args.output), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
