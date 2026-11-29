"""Joint detection and repair pilot for the sharded short-dstar-200k model.

Read verified source shards, sample independent reserved test groups, and fit
safe and collision-verified blind-path reference banks on paired scenes. Calibrate
both distance thresholds on separate development scenes. Evaluate aware and blind
paths from the same held-out scenes with physical collision labels. Run from the
repository root::

    uv run python -m backend.experiments.trajectory_flow.short_dstar_safe_similarity_pilot

The pilot does not claim closed-loop tracking safety.
"""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

from backend.experiments.trajectory_flow.build_safe_signature_bank import (
    reservoir_sample_targets,
    validated_examples_from_targets,
)
from backend.experiments.trajectory_flow.obstacle_blind_dstar import _dstar_reference
from backend.experiments.trajectory_flow.paired_detection_repair import _flag, _score
from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.detection.calibration import (
    calculate_conformal_cutoff,
    cap_unsafe_cutoff,
)
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import (
    MAX_JSON_BYTES,
    digest,
    parse_json,
    publish_jsonl,
    read_record,
)
from backend.src.expert.track import TrackSpec, track_for
from backend.src.mpc.geometry import minimum_clearance
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint

DEFAULT_DATASET = Path(".cache/short-dstar-200k")
DEFAULT_CHECKPOINT = Path(".cache/model-short-dstar-200k")
DEFAULT_OUTPUT = Path(".cache/short-dstar-200k-joint-detection-pilot-10k")
MAX_PILOT_GROUPS = 10_000


def _feature(path: np.ndarray, context) -> np.ndarray:
    if (path.shape != (context.horizon + 1, 2) or
            not np.isfinite(path).all() or len(context.obstacles) != 1):
        raise ValueError("Pilot requires one obstacle and a finite matching trajectory")
    return (path - np.asarray(context.obstacles[0].centers)).ravel()


def _bank_features(aware_path: np.ndarray, blind_path: np.ndarray,
                   blind_clearance: float, context) -> tuple[np.ndarray, np.ndarray | None]:
    """Keep only physically colliding blind paths as unsafe references."""
    safe_feature = _feature(aware_path, context)
    blind_feature = _feature(blind_path, context) if blind_clearance < 0 else None
    return safe_feature, blind_feature


def _pilot_partitions(rows: list[dict], bank_count: int, calibration_count: int,
                      evaluation_count: int, seed: int,
                      reference_groups: set[str] | None = None
                      ) -> tuple[list[dict], list[dict], list[dict]]:
    """Assign every sampled source group to exactly one pilot partition."""
    expected = bank_count + calibration_count + evaluation_count
    if len(rows) != expected:
        raise ValueError("Pilot sample size differs from its split plan")
    groups = [f"{row['dataset_id']}:{row['group_id']}" for row in rows]
    if len(set(groups)) != len(groups):
        raise ValueError("Pilot sample contains duplicate source groups")
    reference_groups = reference_groups or set()
    if len(reference_groups) > bank_count or not reference_groups.issubset(set(groups)):
        raise ValueError("Required unsafe-reference scenes do not fit the reference bank")
    ranked = sorted(rows, key=lambda row: (
        f"{row['dataset_id']}:{row['group_id']}" not in reference_groups,
        digest({"seed": seed, "dataset_id": row["dataset_id"],
                "group_id": row["group_id"]})))
    midpoint = bank_count + calibration_count
    development, evaluation = ranked[:midpoint], ranked[midpoint:]
    return (development[:bank_count],
            development[bank_count:bank_count + calibration_count],
            evaluation[:evaluation_count])


def _verified_pilot_shards(dataset: Path, metadata: dict,
                           shard_count: int) -> tuple[tuple[Path, str], ...]:
    """Verify only the small source subset against checkpoint provenance."""
    provenance = metadata.get("dataset_provenance")
    if not isinstance(provenance, list) or not provenance:
        raise ValueError("Checkpoint has no source-dataset provenance")
    expected = {
        item["dataset_id"]: item["manifest_sha256"]
        for item in provenance
        if isinstance(item, dict)
        and isinstance(item.get("dataset_id"), str)
        and isinstance(item.get("manifest_sha256"), str)
    }
    if len(expected) != len(provenance):
        raise ValueError("Malformed or duplicate checkpoint dataset provenance")
    paths = tuple(sorted(path for path in dataset.glob("batch-*")
                         if path.is_dir())[:shard_count])
    if len(paths) != shard_count:
        raise ValueError("Requested source shard count is unavailable")
    verified = []
    seen = set()
    for path in paths:
        status = read_record(path / "status.json")
        dataset_id = status.get("dataset_id")
        if (status.get("state") != "complete" or dataset_id not in expected or
                dataset_id in seen or
                calculate_file_sha256(path / "frozen.json") != expected[dataset_id]):
            raise ValueError(f"Pilot source shard is incomplete or differs from checkpoint: {path}")
        seen.add(dataset_id)
        verified.append((path, dataset_id))
    return tuple(verified)


def _load_seed_unsafe_paths(samples_path: Path, metadata_path: Path,
                            summary_path: Path, checkpoint_sha256: str,
                            seed_count: int, limit: int
                            ) -> tuple[str, list[tuple[str, str, int, np.ndarray]]]:
    """Load collision paths from the first sampler seeds after artifact checks."""
    metadata, summary = read_record(metadata_path), read_record(summary_path)
    if (metadata.get("schema") != "trajectory-flow-seed-robustness-v1" or
            summary.get("schema") != "trajectory-flow-seed-robustness-summary-v1" or
            metadata.get("checkpoint_sha256") != checkpoint_sha256 or
            summary.get("checkpoint_sha256") != checkpoint_sha256 or
            metadata.get("split") != "test" or metadata.get("store_paths") is not True or
            metadata.get("sampler_seeds", [])[:seed_count] != list(range(seed_count)) or
            summary.get("artifacts", {}).get("samples.jsonl") !=
            calculate_file_sha256(samples_path)):
        raise ValueError("Seed robustness artifacts do not match the requested model and seed range")
    dataset_id = metadata.get("dataset_id")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("Seed robustness metadata has no source dataset identity")
    paths = []
    with samples_path.open("rb") as stream:
        while line := stream.readline(MAX_JSON_BYTES + 1):
            row = parse_json(line, maximum_bytes=MAX_JSON_BYTES)
            if (not isinstance(row, dict) or row.get("sampler_seed") not in range(seed_count)
                    or row.get("collision") is not True):
                continue
            path = np.asarray(row.get("reference"), dtype=np.float64)
            if (path.ndim != 2 or path.shape[1:] != (2,) or
                    not np.isfinite(path).all()):
                raise ValueError("Colliding seed sample has an invalid trajectory")
            paths.append((dataset_id, row["group_id"], row["sampler_seed"], path))
            if len(paths) == limit:
                break
    if not paths:
        raise ValueError("No colliding trajectories found in the selected sampler seeds")
    return dataset_id, paths


def _required_test_targets(shards: tuple[tuple[Path, str], ...],
                           required_groups: set[str],
                           fitted_groups: set[str]) -> list[dict]:
    """Read the exact test targets for seed-bank scenes from their source shard."""
    found = {}
    wanted = {group.split(":", 1)[1] for group in required_groups}
    source_ids = {group.split(":", 1)[0] for group in required_groups}
    for path, dataset_id in shards:
        if dataset_id not in source_ids:
            continue
        with (path / "splits/test.jsonl").open("rb") as stream:
            while line := stream.readline(MAX_JSON_BYTES + 1):
                row = parse_json(line, maximum_bytes=MAX_JSON_BYTES)
                if row.get("group_id") not in wanted:
                    continue
                qualified = f"{dataset_id}:{row['group_id']}"
                if qualified in fitted_groups or qualified in found:
                    raise ValueError("Seed reference group leaked into fit or duplicated")
                if (row.get("dataset_id") != dataset_id or row.get("split") != "test" or
                        row.get("usage") != "reserved_expert_label_not_conformal_score" or
                        row.get("validation", {}).get("valid") is not True):
                    raise ValueError("Invalid source test target for seed unsafe reference")
                found[qualified] = row
    if set(found) != required_groups:
        raise ValueError("Seed robustness scenes are missing from the obstacle-aware test shards")
    return list(found.values())


def run_pilot(dataset: Path, checkpoint: Path, output: Path, *,
              bank_count: int = 5000, calibration_count: int = 1000,
              evaluation_count: int = 4000, shard_count: int = 200,
              seed: int = 20261126,
              alpha: float = 0.1, sampler_steps: int = 16,
              sampler_solver: str = "heun",
              unsafe_fpr_cap: float | None = None,
              unsafe_samples: Path | None = None,
              unsafe_seed_count: int = 16,
              unsafe_limit: int = 10_000) -> dict:
    """Write one new immutable report with paired path-level outcomes."""
    if (any(type(value) is not int or value < 1 for value in
            (bank_count, calibration_count, evaluation_count, shard_count, sampler_steps)) or
            bank_count + calibration_count + evaluation_count > MAX_PILOT_GROUPS or
            shard_count > 200 or sampler_steps > 10000 or
            type(seed) is not int or not 0 <= seed < 2**32 or
            type(unsafe_seed_count) is not int or not 1 <= unsafe_seed_count <= 256 or
            type(unsafe_limit) is not int or not 1 <= unsafe_limit <= 10_000 or
            not 0 < alpha < 1 or sampler_solver not in {"euler", "heun"}):
        raise ValueError("Invalid bounded pilot settings")
    if unsafe_fpr_cap is not None and (
            type(unsafe_fpr_cap) not in (float, int) or not 0 < unsafe_fpr_cap < 1):
        raise ValueError("unsafe_fpr_cap must be a finite fraction in (0, 1)")
    dataset, checkpoint, output = (path.resolve() for path in (dataset, checkpoint, output))
    if (output.exists() or output == dataset or output == checkpoint or
            dataset in output.parents or checkpoint in output.parents or
            output in dataset.parents or output in checkpoint.parents):
        raise ValueError("Pilot output must be a new directory separate from inputs")

    metadata = read_record(checkpoint / "metadata.json")
    if metadata.get("schema") != "trajectory-flow-checkpoint-v1":
        raise ValueError("Expected a completed trajectory-flow checkpoint")
    shards = _verified_pilot_shards(dataset, metadata, shard_count)
    fitted = set(metadata.get("fit_groups") or ())
    fitted.update(metadata.get("validation_groups") or ())
    if not fitted:
        raise ValueError("Checkpoint has no fitted-group provenance")

    seed_dataset_id, unsafe_paths = (None, [])
    seed_metadata_path = seed_summary_path = None
    seed_run_metadata = None
    if unsafe_samples is not None:
        unsafe_samples = unsafe_samples.resolve()
        seed_metadata_path = unsafe_samples.with_name("metadata.json")
        seed_summary_path = unsafe_samples.with_name("summary.json")
        seed_dataset_id, unsafe_paths = _load_seed_unsafe_paths(
            unsafe_samples, seed_metadata_path, seed_summary_path,
            metadata["weights_sha256"], unsafe_seed_count, unsafe_limit)
        seed_run_metadata = read_record(seed_metadata_path)
        required_groups = {f"{seed_dataset_id}:{group}" for _, group, _, _ in unsafe_paths}
    else:
        required_groups = set()

    sample_count = bank_count + calibration_count + evaluation_count
    if len(required_groups) > bank_count:
        raise ValueError("Seed scenes exceed the safe reference partition size")
    with tqdm(shards, desc="Sampling test shards", unit="shard") as progress:
        sampled_random, available_random = reservoir_sample_targets(
            progress, "test", sample_count - len(required_groups),
            np.random.default_rng(seed), fitted, excluded_groups=required_groups)
    required_rows = _required_test_targets(shards, required_groups, fitted) if required_groups else []
    sampled = required_rows + sampled_random
    available = available_random + len(required_groups)
    bank_rows, calibration_rows, evaluation_rows = _pilot_partitions(
        sampled, bank_count, calibration_count, evaluation_count, seed, required_groups)
    chosen = bank_rows + calibration_rows + evaluation_rows
    model = load_flow_checkpoint(checkpoint, expected_sha256=metadata["weights_sha256"])
    with tqdm(chosen, desc="Validating selected scenes", unit="scene") as progress:
        validated = validated_examples_from_targets(progress, model)
    contexts = {
        f"{row['dataset_id']}:{row['target_id']}": example.context
        for row, example in zip(chosen, validated, strict=True)
    }
    radius = float(bank_rows[0]["vehicle"]["footprint_radius"])
    if model.architecture.track is None:
        raise ValueError("Pilot requires a fixed-track model")
    track_spec = TrackSpec(**model.architecture.track)
    track = track_for(track_spec)

    def scene_path(row: dict) -> tuple[object, np.ndarray, float]:
        if float(row["vehicle"]["footprint_radius"]) != radius:
            raise ValueError("Pilot source targets have inconsistent vehicle footprints")
        if TrackSpec(**row["observation"]["track"]) != track_spec:
            raise ValueError("Pilot scene track differs from the checkpoint")
        if row["guidance"]["name"] not in model.guidance:
            raise ValueError("Pilot target guidance is absent from the checkpoint")
        context = contexts[f"{row['dataset_id']}:{row['target_id']}"]
        path = np.asarray(row["y_ref_star"], dtype=np.float64)
        _feature(path, context)
        clearance = minimum_clearance(path, context.obstacles, radius)
        if clearance < 0:
            raise ValueError("Validated obstacle-aware target collides")
        return context, path, clearance

    def paired_paths(row: dict):
        context, aware_path, aware_clearance = scene_path(row)
        scene = Scene.from_record(row["observation"])
        blind_path = _dstar_reference(scene, context.horizon, context.dt)
        _feature(blind_path, context)
        blind_clearance = minimum_clearance(blind_path, context.obstacles, radius)
        return context, (("aware", aware_path, aware_clearance),
                         ("blind", blind_path, blind_clearance))

    safe_features, unsafe_features = [], []
    safe_source_ids, unsafe_source_ids = [], []
    for row in tqdm(bank_rows, desc="Building paired banks", unit="scene"):
        context, aware_path, _ = scene_path(row)
        safe_feature = _feature(aware_path, context)
        source_id = f"{row['dataset_id']}:{row['target_id']}"
        safe_features.append(safe_feature)
        safe_source_ids.append(source_id)
        if unsafe_samples is None:
            blind_path = _dstar_reference(
                Scene.from_record(row["observation"]), context.horizon, context.dt)
            blind_clearance = minimum_clearance(blind_path, context.obstacles, radius)
            _, unsafe_feature = _bank_features(
                aware_path, blind_path, blind_clearance, context)
            if unsafe_feature is not None:
                unsafe_features.append(unsafe_feature)
                unsafe_source_ids.append(source_id)
    if unsafe_samples is not None:
        bank_contexts = {f"{row['dataset_id']}:{row['group_id']}":
                         contexts[f"{row['dataset_id']}:{row['target_id']}"]
                         for row in bank_rows}
        for dataset_id, group_id, sampler_seed, path in unsafe_paths:
            source_group = f"{dataset_id}:{group_id}"
            context = bank_contexts[source_group]
            if path.shape != (context.horizon + 1, 2):
                raise ValueError("Seed trajectory horizon differs from source scene")
            clearance = minimum_clearance(path, context.obstacles, radius)
            if clearance >= 0:
                raise ValueError("Seed trajectory is not colliding in its source scene")
            unsafe_features.append(_feature(path, context))
            unsafe_source_ids.append(f"{source_group}:seed-{sampler_seed}")
    if not unsafe_features:
        raise ValueError("Unsafe reference bank needs colliding blind paths")
    safe_bank, unsafe_bank = np.stack(safe_features), np.stack(unsafe_features)

    calibration_scores = {False: [], True: []}
    safe_calibration_unsafe_scores = []
    for row in tqdm(calibration_rows, desc="Calibrating threshold", unit="scene"):
        context, pair = paired_paths(row)
        by_class = {False: [], True: []}
        safe_unsafe_scores = []
        for _, path, clearance in pair:
            d_safe, d_unsafe = _score(_feature(path, context), safe_bank, unsafe_bank)
            by_class[clearance < 0].append(d_unsafe if clearance < 0 else d_safe)
            if clearance >= 0:
                safe_unsafe_scores.append(d_unsafe)
        for label in (False, True):
            if by_class[label]:
                calibration_scores[label].append(max(by_class[label]))
        safe_calibration_unsafe_scores.append(min(safe_unsafe_scores))
    if min(map(len, calibration_scores.values())) < 20:
        raise ValueError("Threshold calibration needs at least 20 independent groups per class")
    r_safe = calculate_conformal_cutoff(calibration_scores[False], alpha)
    r_unsafe_uncapped = calculate_conformal_cutoff(calibration_scores[True], alpha)
    r_unsafe, unsafe_cap_rank = (
        cap_unsafe_cutoff(r_unsafe_uncapped, safe_calibration_unsafe_scores, unsafe_fpr_cap)
        if unsafe_fpr_cap is not None else (r_unsafe_uncapped, None))
    if not np.isfinite(r_safe) or not np.isfinite(r_unsafe):
        raise ValueError("Pilot calibration requires finite safe and unsafe thresholds")

    results, labels, scores = [], [], []
    statuses = Counter()
    for row in tqdm(evaluation_rows, desc="Detecting and repairing", unit="pair"):
        context, paths = paired_paths(row)
        sampler_seed = int(digest({
            "seed": seed, "dataset_id": row["dataset_id"],
            "group_id": row["group_id"]})[:8], 16)
        pair = []
        for source, path, clearance in paths:
            d_safe, d_unsafe = _score(_feature(path, context), safe_bank, unsafe_bank)
            pair.append((source, path, clearance, d_safe, d_unsafe,
                         _flag(d_safe, d_unsafe, r_safe, r_unsafe)))
        replacement, repair_error = None, None
        if any(item[5] for item in pair):
            try:
                replacement = run_flow_sampling(
                    model, context, row["guidance"]["name"], seed=sampler_seed,
                    steps=sampler_steps, solver=sampler_solver).reference
                _feature(replacement, context)
            except (ValueError, RuntimeError, ArithmeticError) as error:
                repair_error = str(error)[:200]
        for source, path, clearance, d_safe, d_unsafe, flagged in pair:
            after = replacement if flagged and replacement is not None else path
            after_clearance = minimum_clearance(after, context.obstacles, radius)
            status = ("repair_failed" if flagged and replacement is None else
                      "replaced_by_flow_sample" if flagged else "not_flagged")
            statuses[status] += 1
            labels.append(clearance < 0)
            scores.append(d_safe - d_unsafe)
            results.append({
                "source_dataset_id": row["dataset_id"], "source_target_id": row["target_id"],
                "group_id": row["group_id"], "source": source,
                "minimum_obstacle_clearance_m": float(clearance),
                "collision": bool(clearance < 0), "d_safe": d_safe,
                "d_unsafe": d_unsafe, "collision_risk_score": d_safe - d_unsafe,
                "flagged": flagged, "repair_status": status,
                "after_minimum_obstacle_clearance_m": float(after_clearance),
                "after_collision": bool(after_clearance < 0),
                "after_minimum_track_clearance_m": float(np.min(
                    track.boundary_clearance(after, radius))),
                "sampler_seed": sampler_seed if flagged else None,
                "repair_error": repair_error if flagged else None,
            })

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        write_json(staging / "partitions.json", {
            "schema": "short-dstar-joint-detection-partitions-v1",
            "reference": [f"{row['dataset_id']}:{row['target_id']}" for row in bank_rows],
            "calibration": [f"{row['dataset_id']}:{row['target_id']}"
                            for row in calibration_rows],
            "evaluation": [f"{row['dataset_id']}:{row['target_id']}"
                           for row in evaluation_rows],
        })
        np.savez_compressed(
            staging / "detector.npz", safe_references=safe_bank,
            unsafe_references=unsafe_bank,
            safe_source_ids=np.asarray(safe_source_ids, dtype="U"),
            unsafe_source_ids=np.asarray(unsafe_source_ids, dtype="U"),
            r_safe=np.float64(r_safe), r_unsafe=np.float64(r_unsafe),
        )
        publish_jsonl(staging / "trajectories.jsonl", results)
        summary = {
            "schema": "short-dstar-joint-detection-repair-pilot-v1", "status": "complete",
            "dataset_root": str(dataset), "checkpoint_weights_sha256": metadata["weights_sha256"],
            "checkpoint_dataset_id": metadata["dataset_id"],
            "source_shards": [path.name for path, _ in shards],
            "available_test_groups": available, "sampled_test_groups": sample_count,
            "development_groups": bank_count + calibration_count,
            "evaluation_pool_groups": evaluation_count,
            "reference_groups": bank_count, "calibration_groups": calibration_count,
            "evaluation_groups": evaluation_count, "evaluation_trajectories": len(results),
            "reference_noncolliding": len(safe_bank),
            "reference_colliding": len(unsafe_bank),
            "unsafe_reference_source": ("multi-seed flow collisions" if unsafe_samples is not None
                                         else "obstacle-blind D* collisions"),
            "unsafe_seed_count": unsafe_seed_count if unsafe_samples is not None else None,
            "unsafe_seed_source_scenes": len(required_groups),
            "unsafe_seed_trajectories": len(unsafe_paths),
            "unsafe_seed_values": list(range(unsafe_seed_count)) if unsafe_samples is not None else [],
            "unsafe_seed_sampler_steps": (seed_run_metadata["steps"]
                                           if seed_run_metadata is not None else None),
            "unsafe_seed_sampler_solver": (seed_run_metadata["solver"]
                                            if seed_run_metadata is not None else None),
            "unsafe_seed_samples_sha256": (calculate_file_sha256(unsafe_samples)
                                            if unsafe_samples is not None else None),
            "calibration_noncolliding_groups": len(calibration_scores[False]),
            "calibration_colliding_groups": len(calibration_scores[True]),
            "selection_seed": seed, "alpha": alpha,
            "r_safe": r_safe, "r_unsafe": r_unsafe,
            "r_unsafe_uncapped": r_unsafe_uncapped,
            "unsafe_fpr_cap": unsafe_fpr_cap, "unsafe_cap_rank": unsafe_cap_rank,
            "calibration_unsafe_clause_safe_groups": len(safe_calibration_unsafe_scores),
            "calibration_unsafe_clause_false_positive_groups": sum(
                score <= r_unsafe for score in safe_calibration_unsafe_scores),
            "detector_rule": (
                "flag if nearest noncolliding RMS > r_safe or "
                "nearest colliding RMS <= r_unsafe"),
            "risk_score": (
                "nearest noncolliding RMS minus nearest colliding RMS; "
                "larger means more collision-like"),
            "blind_path": "track.reference or centerline_reference; obstacle list ignored",
            "collision_label": "minimum swept obstacle-surface clearance < 0 m for either source",
            "detection_auroc_collision": (
                float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None),
            "auroc_defined": len(set(labels)) == 2,
            "collision_count": sum(labels), "flagged_count": sum(row["flagged"] for row in results),
            "detection_true_positive_count": sum(row["collision"] and row["flagged"]
                                                 for row in results),
            "detection_false_positive_count": sum(not row["collision"] and row["flagged"]
                                                  for row in results),
            "detection_false_negative_count": sum(row["collision"] and not row["flagged"]
                                                  for row in results),
            "repair_status_counts": dict(statuses),
            "by_source": {
                source: {
                    "trajectories": sum(row["source"] == source for row in results),
                    "before_collisions": sum(row["collision"] for row in results
                                             if row["source"] == source),
                    "after_collisions": sum(row["after_collision"] for row in results
                                            if row["source"] == source),
                    "flagged": sum(row["flagged"] for row in results
                                   if row["source"] == source),
                }
                for source in ("aware", "blind")
            },
            "before_collision_count": sum(labels),
            "after_collision_count": sum(row["after_collision"] for row in results),
            "before_mean_obstacle_clearance_m": float(np.mean(
                [row["minimum_obstacle_clearance_m"] for row in results])),
            "after_mean_obstacle_clearance_m": float(np.mean(
                [row["after_minimum_obstacle_clearance_m"] for row in results])),
            "sampler": {"steps": sampler_steps, "solver": sampler_solver,
                        "repair": "fixed-seed obstacle-aware flow replacement when flagged"},
            "detector_artifact_sha256": calculate_file_sha256(staging / "detector.npz"),
            "partitions_sha256": calculate_file_sha256(staging / "partitions.json"),
            "trajectories_sha256": calculate_file_sha256(staging / "trajectories.jsonl"),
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
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bank-groups", type=int, default=5000)
    parser.add_argument("--calibration-groups", type=int, default=1000)
    parser.add_argument("--evaluation-groups", type=int, default=4000)
    parser.add_argument("--shards", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--unsafe-fpr-cap", type=float,
                        help="Cap unsafe radius at this lower quantile of safe calibration distances")
    parser.add_argument("--unsafe-samples", type=Path,
                        help="Seed-robustness samples.jsonl; colliding seed paths replace blind D* bank")
    parser.add_argument("--unsafe-seeds", type=int, default=16,
                        help="Use the first N sampler seeds from the seed-robustness artifact")
    parser.add_argument("--unsafe-limit", type=int, default=10_000,
                        help="Maximum colliding seed trajectories to use")
    parser.add_argument("--sampler-steps", type=int, default=16)
    parser.add_argument("--sampler-solver", choices=("euler", "heun"), default="heun")
    args = parser.parse_args(argv)
    report = run_pilot(
        args.dataset, args.checkpoint, args.output,
        bank_count=args.bank_groups, calibration_count=args.calibration_groups,
        evaluation_count=args.evaluation_groups, shard_count=args.shards,
        seed=args.seed, alpha=args.alpha,
        sampler_steps=args.sampler_steps, sampler_solver=args.sampler_solver,
        unsafe_fpr_cap=args.unsafe_fpr_cap,
        unsafe_samples=args.unsafe_samples,
        unsafe_seed_count=args.unsafe_seeds,
        unsafe_limit=args.unsafe_limit)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
