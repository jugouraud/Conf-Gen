"""Create one obstacle-blind d* sister per source target, then four-way augment."""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from backend.experiments.trajectory_flow.obstacle_blind_dstar import (
    _dstar_reference,
    _obstacles,
)
from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.expert.config import SPLITS
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import (
    MAX_DATASET_JSONL_BYTES,
    MAX_EXPERT_TRAJECTORIES,
    MAX_JSON_BYTES,
    digest,
)
from backend.src.expert.track import track_for
from backend.src.mpc.geometry import minimum_clearance
from tools.augment_trajectory_symmetry import (
    MAX_AUGMENTED_OUTPUT_BYTES,
    VARIANTS,
    augment_shards,
    iter_source_rows,
    validate_target,
)

ALGORITHM = "track.reference-or-centerline_reference; obstacle list ignored"
SISTER_SUFFIX = "-obstacle-blind"


def _write_row(stream, row: dict, *, max_bytes: int, written_bytes: int) -> int:
    encoded = (
        json.dumps(row, sort_keys=True, allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
        + b"\n"
    )
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("Obstacle-blind target exceeds the JSONL row byte limit")
    if written_bytes + len(encoded) > max_bytes:
        raise ValueError("Obstacle-blind sister dataset exceeds its byte budget")
    stream.write(encoded)
    return written_bytes + len(encoded)


def _print_progress(processed: int, total: int) -> None:
    print(f"[obstacle-blind] {processed:,}/{total:,} source targets complete", flush=True)


def _inspect_source(source_root: Path, expected_count: int) -> dict:
    print(
        f"[obstacle-blind] preflight: validating up to {expected_count:,} source rows",
        flush=True,
    )
    target_ids: list[str] = []
    dataset_ids: set[str] = set()
    split_counts: Counter[str] = Counter()
    contract = None
    seen: set[str] = set()
    for row in iter_source_rows(source_root):
        if row.get("schema") != "expert-target-v1":
            raise ValueError("Source contains a non expert-target-v1 record")
        target_id = row.get("target_id")
        if not isinstance(target_id, str) or not target_id or target_id in seen:
            raise ValueError(f"Missing or duplicate source target ID: {target_id}")
        if len(target_id + SISTER_SUFFIX) > 200 or row.get("augmentation") is not None:
            raise ValueError("Source must contain unaugmented targets with bounded IDs")
        if row.get("split") not in SPLITS:
            raise ValueError(f"Unsupported source split for {target_id}")
        if row.get("vehicle", {}).get("kind") != "velocity_disc" or (
            row["vehicle"].get("output") != "xy"
        ):
            raise ValueError(
                "Obstacle-blind d* sisters require velocity_disc/xy targets"
            )
        scene = Scene.from_record(row["observation"])
        if scene.track is None:
            raise ValueError(f"Target has no fixed track: {target_id}")
        current_contract = (row["vehicle"], row["planner"])
        if contract is None:
            contract = current_contract
        elif current_contract != contract:
            raise ValueError(
                "Source targets have incompatible vehicle/planner contracts"
            )
        source_dataset_id = row.get("dataset_id")
        if not isinstance(source_dataset_id, str) or not source_dataset_id:
            raise ValueError(f"Missing dataset ID for {target_id}")
        seen.add(target_id)
        target_ids.append(target_id)
        dataset_ids.add(source_dataset_id)
        split_counts[row["split"]] += 1
        if len(target_ids) > MAX_EXPERT_TRAJECTORIES:
            raise ValueError("Source exceeds the 200,000 original-target limit")
    if len(target_ids) != expected_count:
        raise ValueError(
            f"Expected {expected_count} unaugmented source targets, found {len(target_ids)}"
        )
    if not target_ids or contract is None:
        raise ValueError("Source dataset is empty")
    print(
        f"[obstacle-blind] preflight complete: {len(target_ids):,} targets "
        f"from {len(dataset_ids):,} dataset ID(s)",
        flush=True,
    )
    return {
        "target_ids": target_ids,
        "dataset_ids": sorted(dataset_ids),
        "split_counts": dict(split_counts),
        "vehicle": contract[0],
        "planner": contract[1],
    }


def generate_obstacle_blind_sisters_4x(
    input_root: Path,
    output: Path,
    *,
    expected_source_count: int = MAX_EXPERT_TRAJECTORIES,
    max_output_bytes: int = MAX_AUGMENTED_OUTPUT_BYTES,
    keep_sisters: bool = False,
) -> dict:
    """Publish 4x obstacle-blind targets after computing d* once per source."""
    input_root, output = input_root.resolve(), output.resolve()
    if not input_root.is_dir():
        raise ValueError(f"Input dataset root does not exist: {input_root}")
    if input_root == output or input_root in output.parents:
        raise ValueError("Output must be outside the source dataset")
    if output.exists():
        raise ValueError(f"Refusing to overwrite existing output: {output}")
    if type(expected_source_count) is not int or not 1 <= expected_source_count <= (
        MAX_EXPERT_TRAJECTORIES
    ):
        raise ValueError("expected_source_count must be in 1..200000")
    if type(max_output_bytes) is not int or max_output_bytes < 1:
        raise ValueError("max_output_bytes must be a positive integer")

    source = _inspect_source(input_root, expected_source_count)
    base_dataset_id = digest(
        {
            "schema": "obstacle-blind-dstar-sisters-v1",
            "source_dataset_ids": source["dataset_ids"],
            "source_target_ids": source["target_ids"],
            "algorithm": ALGORITHM,
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    sisters_root = staging / "sisters"
    sisters_path = sisters_root / "dataset.jsonl"
    sister_bytes = 0
    obstacle_clearances: list[float | None] = []
    track_clearances: list[float] = []
    valid_count = 0
    sister_split_counts: Counter[str] = Counter()
    processed = 0
    try:
        print(
            f"[obstacle-blind] computing D* sisters: "
            f"{expected_source_count:,} source targets",
            flush=True,
        )
        sisters_root.mkdir()
        with sisters_path.open("wb") as stream:
            for row in iter_source_rows(input_root):
                if (
                    processed >= expected_source_count
                    or row.get("target_id") != source["target_ids"][processed]
                ):
                    raise ValueError(
                        "Source target order or identity changed after preflight"
                    )
                planner = row["planner"]
                horizon, dt = int(planner["horizon"]), float(planner["dt"])
                scene = Scene.from_record(row["observation"])
                reference = _dstar_reference(scene, horizon, dt)
                base = dict(row)
                base_target_id = f"{row['target_id']}{SISTER_SUFFIX}"
                input_id = digest(
                    {
                        "source_target_id": row["target_id"],
                        "algorithm": "obstacle-blind-dstar-v1",
                    }
                )
                base.update(
                    {
                        "target_id": base_target_id,
                        "dataset_id": base_dataset_id,
                        "input_id": input_id,
                        "seed": int(input_id[:8], 16),
                        "states": reference.tolist(),
                        "controls": (np.diff(reference, axis=0) / dt).tolist(),
                        "y_ref_star": reference.tolist(),
                        "obstacle_blind": True,
                        "obstacle_blind_algorithm": ALGORITHM,
                        "obstacle_blind_source_target_id": row["target_id"],
                        "validation": {},
                    }
                )
                base["validation"] = validate_target(base)
                sister_bytes = _write_row(
                    stream,
                    base,
                    max_bytes=MAX_DATASET_JSONL_BYTES,
                    written_bytes=sister_bytes,
                )
                clearance = minimum_clearance(
                    reference,
                    _obstacles(scene, horizon, dt),
                    row["vehicle"]["footprint_radius"],
                )
                obstacle_clearances.append(
                    float(clearance) if np.isfinite(clearance) else None
                )
                track_clearances.append(
                    float(
                        np.min(
                            track_for(scene.track).boundary_clearance(
                                reference, row["vehicle"]["footprint_radius"]
                            )
                        )
                    )
                )
                valid_count += int(base["validation"].get("valid") is True)
                sister_split_counts[row["split"]] += 1
                processed += 1
                if processed % max(1, expected_source_count // 100) == 0:
                    _print_progress(processed, expected_source_count)
        if (
            processed != expected_source_count
            or dict(sister_split_counts) != source["split_counts"]
        ):
            raise ValueError("Source changed between preflight and sister generation")

        print(
            "[obstacle-blind] augmenting sisters into four variants",
            flush=True,
        )
        augmentation = augment_shards(
            sisters_root,
            staging / "dataset.jsonl",
            max_output_bytes=max_output_bytes,
        )
        if augmentation["output_targets"] != expected_source_count * len(VARIANTS):
            raise ValueError("Four-way augmentation did not produce exactly 4x targets")
        print(
            f"[obstacle-blind] augmentation complete: "
            f"{augmentation['output_targets']:,} targets",
            flush=True,
        )
        if not keep_sisters:
            shutil.rmtree(sisters_root)

        print("[obstacle-blind] writing metadata and checksums", flush=True)
        metadata = {
            "schema": "obstacle-blind-dstar-4x-metadata-v1",
            "status": "complete",
            "source_root": str(input_root),
            "source_dataset_ids": source["dataset_ids"],
            "source_target_count": expected_source_count,
            "source_split_counts": source["split_counts"],
            "obstacle_blind_sister_count": processed,
            "sister_dataset_id": base_dataset_id,
            "final_dataset_id": augmentation["dataset_id"],
            "final_target_count": augmentation["output_targets"],
            "variants": list(VARIANTS),
            "augmentation": "centerline-reflection-and-time-inversion-v1",
            "algorithm": ALGORITHM,
            "max_output_bytes": max_output_bytes,
            "sisters_retained": keep_sisters,
        }
        if keep_sisters:
            metadata["sisters_sha256"] = calculate_file_sha256(sisters_path)
        metadata["dataset_sha256"] = calculate_file_sha256(staging / "dataset.jsonl")
        write_json(staging / "metadata.json", metadata)

        summary = {
            "schema": "obstacle-blind-dstar-4x-summary-v1",
            "source_targets": expected_source_count,
            "obstacle_blind_sisters_computed": processed,
            "final_targets": augmentation["output_targets"],
            "split_targets": {
                split: count * len(VARIANTS)
                for split, count in source["split_counts"].items()
            },
            "obstacle_blind_originals_valid_under_source_obstacles": valid_count,
            "obstacle_blind_originals_with_obstacle_overlap": sum(
                value is not None and value < 0 for value in obstacle_clearances
            ),
            "obstacle_blind_originals_off_track": sum(
                value < 0 for value in track_clearances
            ),
            "minimum_obstacle_clearance_m": min(
                (value for value in obstacle_clearances if value is not None),
                default=None,
            ),
            "minimum_track_clearance_m": min(track_clearances),
            "augmentation_output_bytes": augmentation["output_bytes"],
            "dataset_sha256": metadata["dataset_sha256"],
            "not_a_safety_certificate": True,
        }
        write_json(staging / "summary.json", summary)
        os.replace(staging, output)
        return summary
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--expected-source-count",
        type=int,
        default=MAX_EXPERT_TRAJECTORIES,
        help="Require exactly this many unaugmented originals (default: 200000)",
    )
    parser.add_argument(
        "--max-output-bytes",
        type=int,
        default=MAX_AUGMENTED_OUTPUT_BYTES,
        help="Maximum final 4x JSONL size (default: 32 GiB)",
    )
    parser.add_argument(
        "--keep-sisters",
        action="store_true",
        help="Retain the intermediate 200k obstacle-blind dataset",
    )
    args = parser.parse_args(argv)
    summary = generate_obstacle_blind_sisters_4x(
        args.input_root,
        args.output,
        expected_source_count=args.expected_source_count,
        max_output_bytes=args.max_output_bytes,
        keep_sisters=args.keep_sisters,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
