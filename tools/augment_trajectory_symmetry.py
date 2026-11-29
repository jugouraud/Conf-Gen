"""Combine expert shards and emit four variants of every velocity-disc target.

The variants are the original trajectory, its centerline reflection, the
time-reversed trajectory, and the time-reversed centerline reflection. Output
is one streaming JSONL file so the complete shard set is never held in memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.src.expert.config import (
    DatasetSettings,
    ExecutionSettings,
    ExpertConfig,
    Guidance,
    PlannerSettings,
    VehicleSettings,
)
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import MAX_JSON_BYTES, digest, parse_json, read_record
from backend.src.expert.track import TrackSpec, track_for
from backend.src.expert.validate import run_expert_validation

MAX_SOURCE_TARGETS = 200_000
MAX_AUGMENTED_OUTPUT_BYTES = 32 * 1024**3
VARIANTS = ("original", "mirror", "reverse", "reverse-mirror")
MIRROR_SUFFIX = "-mirror"
REVERSE_SUFFIX = "-reverse"


def _print_progress(label: str, current: int, total: int) -> None:
    width = 24
    fraction = min(current / total, 1.0) if total else 1.0
    filled = int(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    print(
        f"\r{label} [{bar}] {current:,}/{total:,}",
        end="\n" if current >= total else "",
        flush=True,
    )


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = parse_json(line)
            except (UnicodeDecodeError, ValueError) as error:
                raise ValueError(f"Invalid JSONL row {line_number} in {path}") from error
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row {line_number} in {path} is not an object")
            yield row


def _rows_in_dataset(root: Path) -> Iterator[dict]:
    """Read one dataset, preferring its fused JSONL export over target files."""
    dataset = root / "dataset.jsonl"
    if dataset.is_file():
        yield from _read_jsonl(dataset)
        return
    target_root = root / "targets"
    target_paths = tuple(sorted(target_root.glob("*.json"))) if target_root.is_dir() else ()
    if target_paths:
        for path in target_paths:
            row = read_record(path)
            if not isinstance(row, dict):
                raise ValueError(f"Target record is not an object: {path}")
            if path.stem != row.get("target_id"):
                raise ValueError(f"Target filename does not match target_id: {path}")
            yield row
        return
    raise ValueError(f"No dataset.jsonl or targets/*.json found below {root}")


def iter_source_rows(root: Path) -> Iterator[dict]:
    """Stream one dataset or every sorted batch-* shard below a shard root."""
    has_targets = any((root / "targets").glob("*.json"))
    if (root / "dataset.jsonl").is_file() or has_targets:
        yield from _rows_in_dataset(root)
        return
    shards = tuple(sorted(path for path in root.glob("batch-*") if path.is_dir()))
    if not shards:
        raise ValueError(f"No dataset or batch-* shards found below {root}")
    for shard in shards:
        yield from _rows_in_dataset(shard)


def _mirror_points(points: np.ndarray, spec: TrackSpec) -> np.ndarray:
    """Reflect Cartesian points by changing fixed-track coordinates (s, d) to (s, -d)."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim < 2 or points.shape[-1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite Cartesian points with final dimension 2")
    shape = points.shape
    flat = points.reshape(-1, 2)
    track = track_for(spec)
    arc, lateral = track.project(flat)
    mirrored = track.point(arc) - lateral[..., None] * track.normal(arc)
    return mirrored.reshape(shape)


def _mirror_vectors(points: np.ndarray, vectors: np.ndarray, spec: TrackSpec) -> np.ndarray:
    """Transform vectors with the local Jacobian of the centerline reflection."""
    points = np.asarray(points, dtype=np.float64)
    vectors = np.asarray(vectors, dtype=np.float64)
    if points.shape != vectors.shape or points.shape[-1] != 2:
        raise ValueError("Point and vector arrays must have equal (..., 2) shapes")
    if not np.isfinite(vectors).all():
        raise ValueError("Expected finite vectors")
    if not np.any(vectors):
        return np.zeros_like(vectors)
    scale = max(1.0, float(np.max(np.abs(points))))
    epsilon = 1e-6 * scale
    return (
        _mirror_points(points + epsilon * vectors, spec)
        - _mirror_points(points, spec)
    ) / epsilon


def _flip_guidance(
    guidance: dict,
    catalogue: dict[tuple[int, float, int], str],
    flip_side: bool,
) -> dict:
    result = dict(guidance)
    if not flip_side or not result["side"]:
        return result
    side = int(result["side"])
    result["side"] = -side
    opposite_key = (-side, float(result["speed_scale"]), int(result["obstacle_index"]))
    result["name"] = catalogue.get(
        opposite_key, f"{result['name']}{MIRROR_SUFFIX}"
    )
    return result


def _config_for_target(row: dict, guidance: dict) -> ExpertConfig:
    return ExpertConfig(
        VehicleSettings(**row["vehicle"]),
        PlannerSettings(**row["planner"]),
        DatasetSettings(),
        ExecutionSettings(),
        (Guidance(**guidance),),
    )


def validate_target(row: dict) -> dict:
    config = _config_for_target(row, row["guidance"])
    return run_expert_validation(
        Scene.from_record(row["observation"]),
        Guidance(**row["guidance"]),
        config,
        row["states"],
        row["controls"],
        row["timestamps"],
        row["y_ref_star"],
    )


def _variant_suffix(variant: str) -> str:
    return {
        "original": "",
        "mirror": MIRROR_SUFFIX,
        "reverse": REVERSE_SUFFIX,
        "reverse-mirror": REVERSE_SUFFIX + MIRROR_SUFFIX,
    }[variant]


def make_variant(
    row: dict,
    catalogue: dict[tuple[int, float, int], str],
    variant: str,
) -> dict:
    """Create one variant and retain its independent physical validation result."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown trajectory variant: {variant}")
    if row.get("schema") != "expert-target-v1":
        raise ValueError(f"Unsupported target schema for {row.get('target_id')}")
    vehicle = row.get("vehicle", {})
    if vehicle.get("kind") != "velocity_disc" or vehicle.get("output") != "xy":
        raise ValueError("Augmentation currently supports velocity_disc/xy only")
    observation = row.get("observation")
    if not isinstance(observation, dict) or not isinstance(observation.get("track"), dict):
        raise ValueError(f"Target {row.get('target_id')} has no fixed track")

    spec = TrackSpec(**observation["track"])
    states = np.asarray(row["states"], dtype=np.float64)
    source_controls = np.asarray(row["controls"], dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != 2 or source_controls.shape != (len(states) - 1, 2):
        raise ValueError(f"Target {row.get('target_id')} has invalid velocity-disc dimensions")
    timestamps = np.asarray(row["timestamps"], dtype=np.float64)
    dt = float(row["planner"]["dt"])
    if timestamps.shape != (len(states),) or not np.allclose(
        np.diff(timestamps), dt, atol=1e-10, rtol=0
    ):
        raise ValueError(f"Target {row.get('target_id')} has invalid timestamps")
    if variant == "original":
        original = deepcopy(row)
        original["augmentation"] = {
            "kind": "centerline-reflection-and-time-inversion-v1",
            "source_target_id": row["target_id"],
            "variant": variant,
        }
        return original

    mirror = "mirror" in variant
    reverse = "reverse" in variant
    forward_states = _mirror_points(states, spec) if mirror else states.copy()
    variant_states = forward_states[::-1] if reverse else forward_states
    variant_controls = (
        np.diff(variant_states, axis=0) / dt
        if variant != "original"
        else source_controls.copy()
    )

    transformed_observation = deepcopy(observation)
    if mirror:
        transformed_observation["initial_state"] = _mirror_points(
            np.asarray(observation["initial_state"], dtype=np.float64)[None, :], spec
        )[0].tolist()
        transformed_observation["goal"] = _mirror_points(
            np.asarray(observation["goal"], dtype=np.float64)[None, :], spec
        )[0].tolist()
        for obstacle in transformed_observation["obstacles"]:
            obstacle["centers"] = _mirror_points(
                np.asarray(obstacle["centers"], dtype=np.float64), spec
            ).tolist()
    if reverse:
        for obstacle in transformed_observation["obstacles"]:
            obstacle["centers"] = obstacle["centers"][::-1]
        transformed_observation["initial_state"] = variant_states[0].tolist()
        transformed_observation["goal"] = variant_states[-1].tolist()

    initial_velocity = np.asarray(observation["initial_velocity"], dtype=np.float64)
    if mirror:
        initial_velocity = _mirror_vectors(
            np.asarray(observation["initial_state"], dtype=np.float64)[None, :],
            initial_velocity[None, :],
            spec,
        )[0]
    if reverse:
        terminal_velocity = source_controls[-1]
        if mirror:
            terminal_velocity = _mirror_vectors(
                states[-1:], terminal_velocity[None, :], spec
            )[0]
        initial_velocity = -terminal_velocity
    transformed_observation["initial_velocity"] = initial_velocity.tolist()

    flip_side = mirror ^ reverse
    transformed_guidance = _flip_guidance(row["guidance"], catalogue, flip_side)
    suffix = _variant_suffix(variant)
    transformed = deepcopy(row)
    transformed["target_id"] = f"{row['target_id']}{suffix}"
    transformed["scene_id"] = f"{observation['scene_id']}{suffix}"
    transformed["observation"] = transformed_observation
    transformed["guidance"] = transformed_guidance
    transformed["states"] = variant_states.tolist()
    transformed["controls"] = variant_controls.tolist()
    transformed["y_ref_star"] = variant_states.tolist()
    transformed["input_id"] = digest(
        {"source_target_id": row["target_id"], "augmentation": variant}
    )
    transformed["seed"] = int(transformed["input_id"][:8], 16)
    transformed["augmentation"] = {
        "kind": "centerline-reflection-and-time-inversion-v1",
        "source_target_id": row["target_id"],
        "variant": variant,
    }
    if variant != "original":
        transformed["validation"] = validate_target(transformed)
    return transformed


def augment_shards(
    source_root: Path,
    output: Path,
    *,
    max_output_bytes: int = MAX_AUGMENTED_OUTPUT_BYTES,
) -> dict:
    """Stream all shard targets into one atomic combined JSONL output."""
    source_root, output = source_root.resolve(), output.resolve()
    if type(max_output_bytes) is not int or max_output_bytes < 1:
        raise ValueError("max_output_bytes must be a positive integer")
    if not source_root.is_dir():
        raise ValueError(f"Source shard root does not exist: {source_root}")
    if output.exists():
        raise ValueError(f"Refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    source_count = 0
    source_ids: list[str] = []
    source_dataset_ids: set[str] = set()
    catalogue: dict[tuple[int, float, int], str] = {}
    config_contract = None
    print(f"[augment] scanning source targets under {source_root}", flush=True)
    for row in iter_source_rows(source_root):
        source_count += 1
        if source_count % 10000 == 0:
            print(f"[augment] catalogue scan: {source_count:,} targets", flush=True)
        if source_count > MAX_SOURCE_TARGETS:
            raise ValueError(f"Source has more than {MAX_SOURCE_TARGETS} targets")
        target_id = row.get("target_id")
        if not isinstance(target_id, str) or not target_id or any(
            target_id.endswith(suffix)
            for suffix in (MIRROR_SUFFIX, REVERSE_SUFFIX)
        ):
            raise ValueError(f"Invalid or already augmented target ID: {target_id}")
        source_ids.append(target_id)
        source_dataset_ids.add(row["dataset_id"])
        guidance = row["guidance"]
        key = (
            int(guidance["side"]),
            float(guidance["speed_scale"]),
            int(guidance["obstacle_index"]),
        )
        previous_name = catalogue.setdefault(key, guidance["name"])
        if previous_name != guidance["name"]:
            raise ValueError(f"Guidance catalogue is inconsistent for {key}")
        contract = (row["vehicle"], row["planner"])
        if config_contract is None:
            config_contract = contract
        elif config_contract != contract:
            raise ValueError("Shards have incompatible vehicle/planner contracts")
    if not source_count:
        raise ValueError("Source shards contain no target records")
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Duplicate target IDs across source shards")

    print(
        f"[augment] source scan complete: {source_count:,} targets; "
        f"preparing {source_count * len(VARIANTS):,} outputs",
        flush=True,
    )
    vehicle, planner = config_contract
    guidance_records = [
        {
            "name": name,
            "side": side,
            "speed_scale": speed,
            "obstacle_index": obstacle,
        }
        for (side, speed, obstacle), name in catalogue.items()
    ]
    guidance_names = {item["name"] for item in guidance_records}
    for (side, speed, obstacle), name in tuple(catalogue.items()):
        if side:
            mirrored = _flip_guidance(
                {
                    "name": name,
                    "side": side,
                    "speed_scale": speed,
                    "obstacle_index": obstacle,
                },
                catalogue,
                True,
            )
            if mirrored["name"] not in guidance_names:
                guidance_records.append(mirrored)
                guidance_names.add(mirrored["name"])
    ExpertConfig(
        VehicleSettings(**vehicle),
        PlannerSettings(**planner),
        DatasetSettings(),
        ExecutionSettings(),
        tuple(Guidance(**item) for item in guidance_records),
    )

    dataset_id = digest(
        {
            "schema": "trajectory-augmentation-jsonl-v1",
            "source_dataset_ids": sorted(source_dataset_ids),
            "source_target_ids": source_ids,
            "variants": VARIANTS,
        }
    )
    temporary = None
    written = 0
    written_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            print(
                f"[augment] writing {source_count * len(VARIANTS):,} variants",
                flush=True,
            )
            output_total = source_count * len(VARIANTS)
            report_every = max(1, output_total // 100)
            for row in iter_source_rows(source_root):
                for variant in VARIANTS:
                    item = make_variant(row, catalogue, variant)
                    item["dataset_id"] = dataset_id
                    encoded = json.dumps(
                        item, sort_keys=True, allow_nan=False, separators=(",", ":")
                    ).encode() + b"\n"
                    if len(encoded) > MAX_JSON_BYTES:
                        raise ValueError("Augmented JSONL row exceeds the byte limit")
                    if written_bytes + len(encoded) > max_output_bytes:
                        raise ValueError("Augmented JSONL output byte budget exceeded")
                    stream.write(encoded)
                    written_bytes += len(encoded)
                    written += 1
                    if written % report_every == 0 or written == output_total:
                        _print_progress("[augment] output rows", written, output_total)
        temporary.replace(output)
        print(f"[augment] published {written:,} rows to {output}", flush=True)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return {
        "schema": "trajectory-augmentation-jsonl-v1",
        "dataset_id": dataset_id,
        "source_targets": source_count,
        "output_targets": written,
        "output_bytes": written_bytes,
        "variants": VARIANTS,
        "source_dataset_ids": sorted(source_dataset_ids),
        "output": str(output),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root", type=Path, required=True, help="Dataset or batch-* shard root"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Single combined JSONL output file"
    )
    parser.add_argument(
        "--max-output-bytes", type=int, default=MAX_AUGMENTED_OUTPUT_BYTES,
        help="Bound the combined output size (default: 32 GiB)",
    )
    args = parser.parse_args(argv)
    report = augment_shards(
        args.input_root, args.output, max_output_bytes=args.max_output_bytes
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
