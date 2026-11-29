"""Fuse completed expert shards into one independently readable dataset."""

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.config import SPLITS, ExpertConfig
from backend.src.expert.generate import attempt_job
from backend.src.expert.normalize import observation_vector
from backend.src.expert.storage import (
    MAX_DATASET_JSONL_BYTES,
    MAX_JSON_BYTES,
    MAX_RECORD_BYTES,
    dataset_lock,
    digest,
    json_data,
    parse_json,
    publish_record,
    read_record,
)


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
            raise ValueError("Fused dataset JSONL byte budget exceeded")
        self.stream.write(line)
        self.total += len(line)

    def close(self) -> None:
        self.stream.close()


class _Moments:
    def __init__(self) -> None:
        self.count = 0
        self.chunks: list[np.ndarray] = []

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 1:
            values = values[None, :]
        self.chunks.append(values)
        self.count += len(values)

    def record(self, epsilon: float) -> dict:
        if not self.chunks:
            raise ValueError("Cannot normalize an empty fused training split")
        values = np.concatenate(self.chunks, axis=0)
        mean = values.mean(axis=0)
        deviation = values.std(axis=0)
        return {
            "mean": mean.tolist(),
            "scale": np.maximum(deviation, epsilon).tolist(),
            "constant_dimensions": (deviation < epsilon).tolist(),
            "count": self.count,
        }


def _source_rows(path: Path):
    with path.open("rb") as stream:
        while line := stream.readline(MAX_JSON_BYTES + 1):
            yield parse_json(line)


def _read_manifest(path: Path) -> dict:
    manifest = read_record(path / "frozen.json")
    if manifest.get("schema") != "expert-dataset-v1":
        raise ValueError(f"Unsupported expert shard: {path}")
    return manifest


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


def _iter_fused_json(
    records: dict,
    scene_sources: tuple[Path, ...],
    *,
    progress_label: str,
    extra: dict | None = None,
):
    """Encode a fused record canonically while loading only one shard at a time."""
    encoder = json.JSONEncoder(sort_keys=True, allow_nan=False, separators=(",", ":"))
    values = dict(records, **(extra or {}))
    keys = sorted((*values, "scenes"))
    yield "{"
    for key_index, key in enumerate(keys):
        if key_index:
            yield ","
        yield from encoder.iterencode(key)
        yield ":"
        if key == "scenes":
            yield "["
            first_scene = True
            for shard_number, path in enumerate(scene_sources, start=1):
                shard_scenes = _read_manifest(path)["scenes"]
                for scene in shard_scenes:
                    if not first_scene:
                        yield ","
                    yield from encoder.iterencode(scene)
                    first_scene = False
                _print_progress(progress_label, shard_number, len(scene_sources))
            yield "]"
        else:
            yield from encoder.iterencode(values[key])
    yield "}"


def _streamed_digest(records: dict, scene_sources: tuple[Path, ...]) -> str:
    hasher = hashlib.sha256()
    for chunk in _iter_fused_json(
        records, scene_sources, progress_label="[fuse] identity scene shards"
    ):
        hasher.update(chunk.encode("utf-8"))
    return hasher.hexdigest()


def _publish_fused_manifest(
    path: Path,
    records: dict,
    scene_sources: tuple[Path, ...],
    *,
    dataset_id: str,
    config: dict,
) -> None:
    temporary = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            for chunk in _iter_fused_json(
                records,
                scene_sources,
                progress_label="[fuse] writing fused scene manifest",
                extra={"dataset_id": dataset_id, "config": config},
            ):
                encoded = chunk.encode("utf-8")
                total_bytes += len(encoded)
                if total_bytes > MAX_RECORD_BYTES:
                    raise ValueError("Fused manifest exceeds the record byte limit")
                stream.write(encoded)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _fused_normalization(
    config: ExpertConfig,
    target_ids: list[str],
    groups: list[str],
    observation: _Moments,
    y_ref_star: _Moments,
    controls: _Moments,
) -> dict:
    return {
        "status": "fitted",
        "fit_split": "train",
        "target_ids": target_ids,
        "groups": sorted(set(groups)),
        "statistics": {
            "observation_vector": observation.record(config.dataset.normalization_epsilon),
            "y_ref_star": y_ref_star.record(config.dataset.normalization_epsilon),
            "controls": controls.record(config.dataset.normalization_epsilon),
        },
        "observation_order": (
            "state (heading as sin,cos for bicycle), goal x,y, initial velocity x,y"
        ),
        "untransformed": [
            "obstacle trajectories", "timestamps", "map bounds", "IDs",
            "guidance",
        ],
        "ddof": 0,
    }


def fuse_expert_datasets(datasets: tuple[Path, ...], output: Path) -> dict:
    """Rebind completed shards into one valid expert-dataset-v1 artifact.

    Attempt seeds remain tied to their generating shard through the explicit
    ``attempt_seed_sources`` identity, while the fused dataset receives a new
    dataset ID and all exported records are rebound to it.
    """
    if len(datasets) < 2 or len(set(datasets)) != len(datasets):
        raise ValueError("Need at least two distinct expert shards")
    print(f"[fuse] validating {len(datasets):,} shard manifests", flush=True)
    shard_report_every = max(1, len(datasets) // 50)
    first = None
    group_splits: dict[str, str] = {}
    seed_sources = []
    shard_records = []
    scene_ranges = []
    rejected_scenes = []
    ready_scene_count = 0
    requested_pairs = 0
    print("[fuse] checking scene ranges and shard compatibility", flush=True)
    for index, path in enumerate(datasets, start=1):
        manifest = _read_manifest(path)
        if read_record(path / "status.json").get("state") != "complete":
            raise ValueError("All expert shards must be complete before fusion")
        if first is None:
            first = {
                key: manifest[key]
                for key in ("config", "scientific_config", "sources", "runtime", "semantics")
            }
        elif (manifest["config"], manifest["scientific_config"]) != (
            first["config"], first["scientific_config"]
        ):
            raise ValueError("Expert shards have incompatible scientific configurations")
        indices = [row["index"] for row in manifest["scenes"]]
        if not indices or indices != list(range(min(indices), max(indices) + 1)):
            raise ValueError(f"Shard scene indices are not contiguous: {path}")
        if set(group_splits) & set(manifest["group_splits"]):
            raise ValueError("Expert shards overlap group IDs")
        scene_ranges.append((min(indices), max(indices) + 1, path))
        group_splits.update(manifest["group_splits"])
        ready_scene_count += sum(row["status"] == "ready" for row in manifest["scenes"])
        requested_pairs += sum(
            1 if "guidance_index" in row else len(manifest["config"]["guidance"])
            for row in manifest["scenes"] if row["status"] == "ready"
        )
        rejected_scenes.extend(
            row for row in manifest["scenes"] if row["status"] == "rejected"
        )
        seed_sources.append({
            "start": min(indices), "end": max(indices) + 1,
            "dataset_id": manifest["dataset_id"],
        })
        shard_records.append({
            "path": str(path), "dataset_id": manifest["dataset_id"],
            "scenes": len(indices),
        })
        if index % shard_report_every == 0 or index == len(datasets):
            _print_progress("[fuse] validated shards", index, len(datasets))
    if first is None:
        raise ValueError("No expert shard manifests found")
    scene_ranges.sort(key=lambda item: item[0])
    for previous, current in zip(scene_ranges, scene_ranges[1:]):
        if previous[1] > current[0]:
            raise ValueError("Expert shards overlap scene indices")
        if previous[1] < current[0]:
            raise ValueError("Expert shard scene ranges are not adjacent")
    scene_sources = tuple(item[2] for item in scene_ranges)
    seed_sources.sort(key=lambda row: row["start"])
    rejected_scenes.sort(key=lambda row: row["index"])

    repository_root = Path(__file__).resolve().parents[3]
    print("[fuse] hashing source code for dataset identity", flush=True)
    sources = {
        name: calculate_file_sha256(repository_root / name)
        for name in first["sources"]
    }
    print("[fuse] computing fused dataset identity", flush=True)
    identity = {
        "schema": "expert-dataset-v1",
        "scientific_config": first["scientific_config"],
        "group_splits": group_splits,
        "scene_source": {
            "kind": "fused_expert_shards",
            "shards": shard_records,
        },
        "attempt_seed_sources": seed_sources,
        "sources": sources,
        "runtime": first["runtime"],
        "semantics": first["semantics"],
    }
    dataset_id = _streamed_digest(identity, scene_sources)
    config = ExpertConfig.from_record(first["config"])
    attempt_manifest = dict(
        identity,
        dataset_id=dataset_id,
        config=first["config"],
    )

    with dataset_lock(output):
        if any(item.name != ".writer.lock" for item in output.iterdir()):
            raise ValueError("Fused output must be a new or empty directory")
        _publish_fused_manifest(
            output / "frozen.json",
            identity,
            scene_sources,
            dataset_id=dataset_id,
            config=first["config"],
        )
        (output / "attempts").mkdir()
        (output / "targets").mkdir()
        (output / "splits").mkdir()

        outcomes = []
        target_ids: list[str] = []
        normalization_target_ids: list[str] = []
        normalization_groups: list[str] = []
        split_targets = Counter()
        guidance_counts = Counter()
        failure_counts = Counter()
        clearance_values: list[float] = []
        goal_errors: list[float] = []
        residuals: list[float] = []
        solver_times: list[float] = []
        worker_times: list[float] = []
        targets_per_scene: Counter[str] = Counter()
        observation_moments, y_ref_moments, control_moments = _Moments(), _Moments(), _Moments()
        temp_paths = []
        writers = {}
        try:
            attempt_input_ids = {}
            for name in ("dataset.jsonl", *(f"splits/{split}.jsonl" for split in SPLITS)):
                file_descriptor, temporary_name = tempfile.mkstemp(
                    dir=output, prefix=".fused-", suffix=".jsonl"
                )
                os.close(file_descriptor)
                temporary = Path(temporary_name)
                temp_paths.append((temporary, output / name))
                writers[name] = _JsonlWriter(temporary)

            generation_sessions = []
            total_shards = len(datasets)
            for shard_number, shard_path in enumerate(datasets, start=1):
                shard_manifest = _read_manifest(shard_path)
                scenes_by_index = {
                    row["index"]: row for row in shard_manifest["scenes"]
                }
                shard_index = read_record(shard_path / "index.json")
                outcomes.extend(shard_index["outcomes"])
                attempt_files = [
                    name for name in shard_index["files"]
                    if name.startswith("attempts/")
                ]
                print(
                    f"[fuse] shard {shard_number:,}/{total_shards:,}: "
                    f"{len(shard_index['outcomes']):,} outcomes, "
                    f"{len(attempt_files):,} attempt records",
                    flush=True,
                )
                outcome_total = len(shard_index["outcomes"])
                outcome_every = max(1, outcome_total // 10)
                for outcome_number, outcome in enumerate(
                    shard_index["outcomes"], start=1
                ):
                    result = read_record(
                        shard_path / "attempts" / f"{outcome['attempt_id']}.json"
                    )["payload"]["result"]
                    if not result.get("eligible"):
                        failure_counts[result["status"]] += 1
                    if (
                        outcome_number % outcome_every == 0
                        or outcome_number == outcome_total
                    ):
                        _print_progress(
                            f"[fuse] shard {shard_number} outcomes",
                            outcome_number,
                            outcome_total,
                        )

                attempt_total = len(attempt_files)
                attempt_every = max(1, attempt_total // 10)
                for attempt_number, attempt_name in enumerate(attempt_files, start=1):
                    source_attempt = read_record(shard_path / attempt_name)["payload"]
                    old_job = source_attempt["job"]
                    row = scenes_by_index[old_job["scene_index"]]
                    job = attempt_job(
                        attempt_manifest, row, old_job["guidance_index"],
                        old_job["guess"], old_job["retry"],
                    )
                    payload = {"input_id": digest(job), "job": job, "result": source_attempt["result"]}
                    attempt_input_ids[job["attempt_id"]] = payload["input_id"]
                    publish_record(
                        output / "attempts" / f"{job['attempt_id']}.json",
                        {"payload_sha256": digest(payload), "payload": payload},
                    )
                    result = payload["result"]
                    if "runtime_seconds" in result:
                        solver_times.append(result["runtime_seconds"])
                    if "worker_seconds" in result:
                        worker_times.append(result["worker_seconds"])
                    if (
                        attempt_number % attempt_every == 0
                        or attempt_number == attempt_total
                    ):
                        _print_progress(
                            f"[fuse] shard {shard_number} attempts",
                            attempt_number,
                            attempt_total,
                        )

                target_total = int(
                    read_record(shard_path / "summary.json")["metrics"]["validated_targets"]
                )
                print(
                    f"[fuse] shard {shard_number}: rebinding "
                    f"{target_total:,} target records",
                    flush=True,
                )
                target_every = max(1, target_total // 10)
                shard_target_count = 0
                for row in _source_rows(shard_path / "dataset.jsonl"):
                    row = dict(row, dataset_id=dataset_id)
                    row["input_id"] = attempt_input_ids[row["target_id"]]
                    target_id = row["target_id"]
                    if target_id in target_ids:
                        raise ValueError("Duplicate target ID while fusing expert shards")
                    publish_record(output / "targets" / f"{target_id}.json", row)
                    writers["dataset.jsonl"].write(row)
                    writers[f"splits/{row['split']}.jsonl"].write(row)
                    target_ids.append(target_id)
                    if row["split"] == "train":
                        normalization_target_ids.append(target_id)
                        normalization_groups.append(row["group_id"])
                    split_targets[row["split"]] += 1
                    guidance_counts[row["guidance"]["name"]] += 1
                    targets_per_scene[row["scene_id"]] += 1
                    validation = row["validation"]
                    if validation["minimum_clearance"] is not None:
                        clearance_values.append(validation["minimum_clearance"])
                    goal_errors.append(validation["goal_error"])
                    residuals.append(validation["maximum_constraint_residual"])
                    if row["split"] == "train":
                        observation_moments.update(observation_vector(row, config))
                        y_ref_moments.update(np.asarray(row["y_ref_star"]))
                        control_moments.update(np.asarray(row["controls"]))
                    shard_target_count += 1
                    if (
                        shard_target_count % target_every == 0
                        or shard_target_count == target_total
                    ):
                        _print_progress(
                            f"[fuse] shard {shard_number} targets",
                            shard_target_count,
                            target_total,
                        )
                sessions = read_record(shard_path / "generation_sessions.json")
                generation_sessions.extend(
                    dict(session, shard_dataset_id=shard_manifest["dataset_id"])
                    for session in sessions
                )
            for writer in writers.values():
                writer.close()
            print("[fuse] publishing combined JSONL and normalization", flush=True)
            for temporary, destination in temp_paths:
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary.replace(destination)
            temp_paths.clear()

            normalization = _fused_normalization(
                config, normalization_target_ids, normalization_groups,
                observation_moments, y_ref_moments, control_moments,
            )
            publish_record(output / "normalization.json", normalization)
            publish_record(output / "generation_sessions.json", generation_sessions)

            files = [
                "dataset.jsonl",
                *(f"splits/{split}.jsonl" for split in SPLITS),
                *(f"targets/{target_id}.json" for target_id in target_ids),
                *(f"attempts/{outcome['attempt_id']}.json" for outcome in outcomes),
            ]
            print(f"[fuse] checksumming {len(files):,} artifact files", flush=True)
            checksums = {}
            checksum_every = max(1, len(files) // 100)
            for index, name in enumerate(files, start=1):
                checksums[name] = calculate_file_sha256(output / name)
                if index % checksum_every == 0 or index == len(files):
                    _print_progress("[fuse] artifact checksums", index, len(files))
            publish_record(
                output / "index.json",
                {
                    "dataset_id": dataset_id,
                    "target_ids": target_ids,
                    "outcomes": outcomes,
                    "rejected_scenes": rejected_scenes,
                    "files": checksums,
                },
            )
            scene_count = sum(item["scenes"] for item in shard_records)
            ready = ready_scene_count
            eligible = sum(item.get("eligible", False) for item in outcomes)
            metrics = {
                "scenes": scene_count, "ready_scenes": ready,
                "rejected_scenes": scene_count - ready,
                "attempts": len(outcomes), "eligible_attempts": eligible,
                "attempt_acceptance_rate": eligible / len(outcomes) if outcomes else 0,
                "requested_scene_guidance_pairs": requested_pairs,
                "validated_targets": len(target_ids),
                "pair_acceptance_rate": len(target_ids) / requested_pairs
                if requested_pairs else 0,
                "failure_counts": dict(failure_counts),
                "split_targets": {split: split_targets[split] for split in SPLITS},
                "split_groups": {
                    split: sum(value == split for value in group_splits.values())
                    for split in SPLITS
                },
                "minimum_clearance": min(clearance_values, default=None),
                "mean_clearance": float(np.mean(clearance_values)) if clearance_values else None,
                "maximum_goal_error": max(goal_errors, default=None),
                "mean_goal_error": float(np.mean(goal_errors)) if goal_errors else None,
                "maximum_constraint_residual": max(residuals, default=None),
                "scenes_with_multiple_maneuvers": sum(value > 1 for value in targets_per_scene.values()),
                "minimum_pairwise_reference_rms": None,
                "mean_pairwise_reference_rms": None,
                "guidance_counts": dict(guidance_counts),
                "solver_seconds_sum": sum(solver_times),
                "worker_seconds_sum": sum(worker_times),
                "mean_solver_seconds": float(np.mean(solver_times)) if solver_times else None,
                "p95_worker_seconds": float(np.quantile(worker_times, 0.95)) if worker_times else None,
            }
            summary = {
                "schema": "expert-summary-v1", "dataset_id": dataset_id,
                "status": "complete",
                "validation": {"valid": None, "status": "not_run",
                                "reason": "Post-fusion audit skipped; shard receipts were rebound and checksummed."},
                "metrics": metrics, "generation_sessions": generation_sessions,
                "artifacts": {
                    name: calculate_file_sha256(output / name)
                    for name in ("frozen.json", "index.json", "normalization.json", "generation_sessions.json")
                },
                "limitations": [
                    "Procedural references are heuristic, independently validated candidates, not optimal plans.",
                    "Fusion preserves source attempt seeds through attempt_seed_sources; run the full audit before publication.",
                    "Targets are expert solutions, not deployed-generator conformal calibration samples.",
                ],
            }
            publish_record(output / "summary.json", summary)
            publish_record(
                output / "status.json",
                {"state": "complete", "dataset_id": dataset_id,
                 "summary_sha256": calculate_file_sha256(output / "summary.json")},
            )
            print(
                f"[fuse] complete: {len(target_ids):,} targets from "
                f"{scene_count:,} scenes at {output}",
                flush=True,
            )
            return summary
        finally:
            for writer in writers.values():
                if not writer.stream.closed:
                    writer.close()
            for temporary, _ in temp_paths:
                temporary.unlink(missing_ok=True)
