"""Measure same-scene trajectory safety across diffusion sampler seeds."""

import argparse
import heapq
import json
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.expert.config import SPLITS
from backend.src.expert.storage import MAX_JSON_BYTES, digest, parse_json, read_record
from backend.src.mpc.geometry import minimum_clearance
from backend.src.trajectory_flow.data import context_from_target
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint


def _iter_jsonl(path: Path):
    with path.open("rb") as stream:
        while line := stream.readline(MAX_JSON_BYTES + 1):
            yield parse_json(line)


def _select_targets(path: Path, count: int, selection_seed: int) -> list[dict]:
    """Select deterministic, scene-unique rows without loading a whole split."""
    selected: list[tuple[int, str, dict]] = []
    seen = set()
    for row in _iter_jsonl(path):
        if row["scene_id"] in seen:
            continue
        seen.add(row["scene_id"])
        rank = int(digest({"seed": selection_seed, "scene_id": row["scene_id"]})[:16], 16)
        item = (rank, row["scene_id"], row)
        if len(selected) < count:
            heapq.heappush(selected, item)
        elif item[:2] > selected[0][:2]:
            heapq.heapreplace(selected, item)
    if len(selected) < count:
        raise ValueError(f"Requested {count} scenes but only found {len(selected)}")
    return [row for _, _, row in sorted(selected, key=lambda item: item[:2])]


def run_seed_robustness(
    dataset: Path,
    checkpoint: Path,
    trusted_sha256: str,
    output: Path,
    *,
    split: str = "test",
    scene_count: int = 256,
    seeds: tuple[int, ...] = tuple(range(32)),
    selection_seed: int = 20261123,
    steps: int = 32,
    solver: str = "heun",
    store_paths: bool = False,
) -> dict:
    """Evaluate fixed scenes repeatedly, changing only the sampler seed."""
    if split not in SPLITS:
        raise ValueError("Unknown evaluation split")
    if type(scene_count) is not int or not 1 <= scene_count <= 4096:
        raise ValueError("scene_count must be in 1..4096")
    if not seeds or len(seeds) > 256 or len(set(seeds)) != len(seeds):
        raise ValueError("Use 1..256 distinct sampler seeds")
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Sampler seeds must be uint32 integers")
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("steps must be a positive bounded integer")
    if solver not in {"euler", "heun"}:
        raise ValueError("solver must be Euler or Heun")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Seed-robustness output must be new or empty")

    manifest = read_record(dataset / "frozen.json")
    checkpoint_metadata = read_record(checkpoint / "metadata.json")
    if checkpoint_metadata.get("dataset_id") != manifest["dataset_id"]:
        provenance = checkpoint_metadata.get("dataset_provenance") or ()
        if manifest["dataset_id"] not in {item.get("dataset_id") for item in provenance}:
            raise ValueError("Checkpoint was not trained from the selected dataset")
    model = load_flow_checkpoint(checkpoint, expected_sha256=trusted_sha256)
    architecture = model.architecture
    target_rows = _select_targets(
        dataset / "splits" / f"{split}.jsonl", scene_count, selection_seed
    )
    if any(row["guidance"]["name"] not in model.guidance for row in target_rows):
        raise ValueError("Selected scene guidance is absent from the checkpoint")

    output.mkdir(parents=True, exist_ok=True)
    results, scene_metrics = [], []
    status_counts = Counter()
    collision_clearances, track_clearances = [], []
    mixed_scene_ids = []
    print(
        f"Seed robustness: {len(target_rows)} fixed {split} scenes x "
        f"{len(seeds)} sampler seeds ({len(target_rows) * len(seeds)} samples).",
        flush=True,
    )
    with threadpool_limits(limits=2):
        for scene_index, row in enumerate(target_rows, start=1):
            context, _, track_record = context_from_target(
                row, architecture.horizon, architecture.dt, manifest["dataset_id"]
            )
            if track_record != architecture.track:
                raise ValueError("Selected scene track differs from model geometry")
            from backend.src.expert.track import TrackSpec, track_for

            track = track_for(TrackSpec(**track_record))
            scene_safe = scene_collisions = scene_off_track = scene_failures = 0
            scene_clearances, scene_track_clearances = [], []
            for sampler_seed in seeds:
                try:
                    sample = run_flow_sampling(
                        model, context, row["guidance"]["name"], seed=sampler_seed,
                        steps=steps, solver=solver,
                    )
                    obstacle_clearance = float(
                        minimum_clearance(
                            sample.reference, context.obstacles,
                            manifest["config"]["vehicle"]["footprint_radius"],
                        )
                    )
                    track_clearance = float(
                        np.min(track.boundary_clearance(
                            sample.reference,
                            manifest["config"]["vehicle"]["footprint_radius"],
                        ))
                    )
                    collision = obstacle_clearance < 0
                    off_track = track_clearance < 0
                    safe = not collision and not off_track
                    status = "collision" if collision else "off_track" if off_track else "safe"
                    status_counts[status] += 1
                    scene_collisions += int(collision)
                    scene_off_track += int(off_track)
                    scene_safe += int(safe)
                    scene_clearances.append(obstacle_clearance)
                    scene_track_clearances.append(track_clearance)
                    collision_clearances.append(obstacle_clearance)
                    track_clearances.append(track_clearance)
                    result = {
                        "scene_id": row["scene_id"], "group_id": row["group_id"],
                        "sampler_seed": sampler_seed, "status": status,
                        "collision": collision, "off_track": off_track, "safe": safe,
                        "minimum_obstacle_clearance_m": obstacle_clearance,
                        "minimum_track_clearance_m": track_clearance,
                        "latency_seconds": sample.latency_seconds,
                    }
                    if store_paths:
                        result["reference"] = sample.reference.tolist()
                except (ValueError, FloatingPointError, OverflowError) as exc:
                    status_counts["sampling_failure"] += 1
                    scene_failures += 1
                    result = {
                        "scene_id": row["scene_id"], "group_id": row["group_id"],
                        "sampler_seed": sampler_seed, "status": "sampling_failure",
                        "error": str(exc)[:200],
                    }
                results.append(result)
            mixed = scene_safe > 0 and scene_collisions > 0
            if mixed:
                mixed_scene_ids.append(row["scene_id"])
            scene_metrics.append({
                "scene_id": row["scene_id"], "group_id": row["group_id"],
                "safe_samples": scene_safe, "collision_samples": scene_collisions,
                "off_track_samples": scene_off_track, "sampling_failures": scene_failures,
                "mixed_safe_collision": mixed,
                "minimum_obstacle_clearance_m": min(scene_clearances, default=None),
                "minimum_track_clearance_m": min(scene_track_clearances, default=None),
            })
            if scene_index == len(target_rows) or scene_index % max(1, len(target_rows) // 20) == 0:
                print(
                    f"Seed robustness: {scene_index}/{len(target_rows)} scenes complete; "
                    f"mixed={len(mixed_scene_ids)}.", flush=True,
                )

    write_json(output / "metadata.json", {
        "schema": "trajectory-flow-seed-robustness-v1",
        "dataset_id": manifest["dataset_id"],
        "checkpoint": str(checkpoint), "checkpoint_sha256": trusted_sha256,
        "split": split, "scene_count": len(target_rows),
        "sampler_seeds": list(seeds), "selection_seed": selection_seed,
        "solver": solver, "steps": steps, "store_paths": store_paths,
        "collision_definition": "minimum swept obstacle-surface clearance < 0 m",
        "safe_definition": "no obstacle collision and no track-boundary violation",
    })
    from backend.src.expert.storage import publish_jsonl

    publish_jsonl(output / "samples.jsonl", results)
    samples = len(results)
    summary = {
        "schema": "trajectory-flow-seed-robustness-summary-v1",
        "dataset_id": manifest["dataset_id"],
        "checkpoint_sha256": trusted_sha256,
        "scenes": len(target_rows), "samples": samples,
        "sampler_seeds": len(seeds), "status_counts": dict(status_counts),
        "sample_collision_fraction": status_counts["collision"] / samples,
        "sample_safe_fraction": status_counts["safe"] / samples,
        "mixed_safe_collision_scenes": len(mixed_scene_ids),
        "mixed_safe_collision_fraction": len(mixed_scene_ids) / len(target_rows),
        "mixed_scene_ids": mixed_scene_ids,
        "minimum_obstacle_clearance_m": min(collision_clearances, default=None),
        "p05_obstacle_clearance_m": float(np.quantile(collision_clearances, 0.05))
        if collision_clearances else None,
        "minimum_track_clearance_m": min(track_clearances, default=None),
        "scene_metrics": scene_metrics,
        "artifacts": {"metadata.json": calculate_file_sha256(output / "metadata.json"),
                       "samples.jsonl": calculate_file_sha256(output / "samples.jsonl")},
        "not_a_safety_certificate": True,
    }
    write_json(output / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--scenes", type=int, default=256)
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--selection-seed", type=int, default=20261123)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--solver", choices=("euler", "heun"), default="heun")
    parser.add_argument("--store-paths", action="store_true")
    args = parser.parse_args(argv)
    if type(args.seeds) is not int or not 1 <= args.seeds <= 256:
        parser.error("--seeds must be in 1..256")
    if not 0 <= args.seed_start < 2**32 or args.seed_start + args.seeds > 2**32:
        parser.error("sampler seed range exceeds uint32")
    summary = run_seed_robustness(
        args.dataset, args.checkpoint, args.sha256, args.output,
        split=args.split, scene_count=args.scenes,
        seeds=tuple(range(args.seed_start, args.seed_start + args.seeds)),
        selection_seed=args.selection_seed, steps=args.steps,
        solver=args.solver, store_paths=args.store_paths,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
