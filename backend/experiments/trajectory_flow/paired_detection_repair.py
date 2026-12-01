"""Calibrate paired detection and flow repair for the future arbitrary-endpoint 4x model.

Run only after the 4x checkpoint is complete. Sample original test variants;
generate an obstacle-blind D* path from each selected aware scene on demand.
The configurable test cohort is split 50% reference, 10% calibration, and 40%
evaluation. Safe references are aware paths; unsafe references are blind paths
that physically collide. All evaluation labels use swept obstacle clearance.

From the repository root::

    uv run python -m backend.experiments.trajectory_flow.paired_detection_repair

The output has the frozen reference bank and thresholds in detector.npz,
summary.json, and one before/after record per trajectory in trajectories.jsonl.
No closed-loop tracking claim is made.

With --anchor-comparison, consume one completed trajectory-anchor detection
result instead of the 4x data. Sweep mixed steering toward a retrieved safe
anchor with the original seed, including lambda=1. Use --legacy-reseed for
the historical independent-seed replacement baseline.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.trajectory_flow.anchor_data import (
    context_from_scene,
    iter_records,
    physical_fingerprint,
)
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.experiments.trajectory_flow.obstacle_blind_dstar import _dstar_reference
from backend.src.common.storage import calculate_file_sha256, relocate_path, write_json
from backend.src.detection.calibration import (
    calculate_conformal_cutoff,
    cap_unsafe_cutoff,
)
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import (
    digest,
    parse_json,
    publish_jsonl,
    publish_record,
    read_record,
)
from backend.src.expert.track import TrackSpec, track_for
from backend.src.mpc.geometry import minimum_clearance
from backend.src.trajectory_flow.data import context_from_target
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint

DEFAULT_AWARE = Path(".cache/short-dstar-200k-arbitrary-1k-4x.jsonl")
DEFAULT_CHECKPOINT = Path(".cache/trained-short-dstar-200k-arbitrary-1k-4x")
DEFAULT_OUTPUT = Path(".cache/short-dstar-200k-paired-detection-repair")
MAX_TARGET_LINE_BYTES = 16 * 1024 * 1024
MAX_TEST_GROUPS = 50_000
TRUSTED_ORIGINAL = re.compile(rb'"variant"\s*:\s*"original"')
TRUSTED_TEST = re.compile(rb'"split"\s*:\s*"test"')


def _original_test(row: dict) -> bool:
    augmentation = row.get("augmentation")
    return row.get("split") == "test" and isinstance(augmentation, dict) and (
        augmentation.get("variant") == "original")


def _sample_test_rows(path: Path, metadata: dict, count: int,
                      seed: int, *, trusted: bool = False) -> tuple[list[dict], int]:
    """Reservoir-sample original test scenes; optionally verify the full 4x file."""
    expected_hash = metadata.get("expert_manifest_sha256")
    dataset_id = metadata.get("dataset_id")
    if (not isinstance(expected_hash, str) or len(expected_hash) != 64 or
            not dataset_id):
        raise ValueError("Checkpoint lacks an aware dataset identity and checksum")
    selected = []
    seen_ids, seen_groups = set(), set()
    total = 0
    rng = np.random.default_rng(seed)
    checksum = hashlib.sha256()
    with path.open("rb") as stream, tqdm(total=path.stat().st_size,
                                         desc=("Sampling 4x test scenes" if trusted else
                                               "Verifying and sampling 4x test scenes"),
                                         unit="B", unit_scale=True,
                                         mininterval=2) as progress:
        while line := stream.readline(MAX_TARGET_LINE_BYTES + 1):
            progress.update(len(line))
            if len(line) > MAX_TARGET_LINE_BYTES:
                raise ValueError("Aware dataset row exceeds byte limit")
            if trusted:
                # The known 4x writer places the variant in the first bytes;
                # keep a general JSON whitespace fallback for other trusted JSONL.
                head = line[:256]
                if b'"variant":"' in head:
                    if b'"variant":"original"' not in head:
                        continue
                elif not TRUSTED_ORIGINAL.search(line):
                    continue
                if b'"split":"test"' not in line and not TRUSTED_TEST.search(line):
                    continue
                row = json.loads(line)
            else:
                row = parse_json(line, maximum_bytes=MAX_TARGET_LINE_BYTES)
                if not isinstance(row, dict):
                    raise ValueError("Non-object aware dataset row")
                checksum.update(line)
            if not _original_test(row):
                continue
            if not trusted:
                source_id = row["augmentation"].get("source_target_id")
                group_id = row.get("group_id")
                if (row.get("schema") != "expert-target-v1" or
                        row.get("dataset_id") != dataset_id or
                        row.get("target_id") != source_id or
                        row.get("usage") != "reserved_expert_label_not_conformal_score" or
                        row.get("validation", {}).get("valid") is not True or
                        not isinstance(source_id, str) or not source_id or
                        not isinstance(group_id, str) or not group_id or
                        source_id in seen_ids or group_id in seen_groups):
                    raise ValueError("Invalid or duplicate original test group")
                seen_ids.add(source_id)
                seen_groups.add(group_id)
            total += 1
            if len(selected) < count:
                selected.append(row)
            else:
                replacement = int(rng.integers(total))
                if replacement < count:
                    selected[replacement] = row
    if not trusted and checksum.hexdigest() != expected_hash:
        raise ValueError("Aware 4x dataset differs from the checkpoint")
    if total < count:
        raise ValueError(f"Requested {count} test groups but found {total}")
    return selected, total


def _partition_rows(rows: list[dict], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    """Use every sampled scene in exactly one independent pilot-style partition."""
    ranked = sorted(rows, key=lambda row: digest({
        "seed": seed, "group": row["group_id"]}))
    bank_count, calibration_count = len(rows) // 2, len(rows) // 10
    return (ranked[:bank_count],
            ranked[bank_count:bank_count + calibration_count],
            ranked[bank_count + calibration_count:])


def _feature(path: np.ndarray, context) -> np.ndarray:
    if path.shape != (context.horizon + 1, 2) or not np.isfinite(path).all():
        raise ValueError("Invalid trajectory shape or values")
    if len(context.obstacles) != 1:
        raise ValueError("This paired experiment requires exactly one obstacle")
    # Relative positions remove the arbitrary global scene origin. No clearance
    # or collision label enters the detector's feature or frozen thresholds.
    return (path - np.asarray(context.obstacles[0].centers)).ravel()


def _distances(feature: np.ndarray, bank: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((bank - feature) ** 2, axis=1))


def _score(feature: np.ndarray, safe_bank: np.ndarray,
           unsafe_bank: np.ndarray) -> tuple[float, float]:
    return float(_distances(feature, safe_bank).min()), float(_distances(feature, unsafe_bank).min())


def _flag(d_safe: float, d_unsafe: float, r_safe: float, r_unsafe: float) -> bool:
    return d_safe > r_safe or d_unsafe <= r_unsafe


def run_experiment(aware_root: Path, checkpoint: Path, output: Path, *,
                   test_groups: int = 10_000, seed: int = 20261126,
                   alpha: float = 0.1, sampler_steps: int = 16,
                   sampler_solver: str = "heun",
                   unsafe_fpr_cap: float | None = None,
                   trusted_aware: bool = False) -> dict:
    """Write a new, complete report directory; never alter source artifacts."""
    if (type(test_groups) is not int or not 200 <= test_groups <= MAX_TEST_GROUPS or
            type(sampler_steps) is not int or not 1 <= sampler_steps <= 10000 or
            type(seed) is not int or not 0 <= seed < 2**32 or
            not 0 < alpha < 1 or sampler_solver not in {"euler", "heun"} or
            type(trusted_aware) is not bool):
        raise ValueError("Invalid bounded experiment settings")
    if unsafe_fpr_cap is not None and (
            type(unsafe_fpr_cap) not in (float, int) or not 0 < unsafe_fpr_cap < 1):
        raise ValueError("unsafe_fpr_cap must be a finite fraction in (0, 1)")
    aware_root, checkpoint, output = (
        path.resolve() for path in (aware_root, checkpoint, output))
    if output.exists():
        raise ValueError(f"Refusing to overwrite experiment output: {output}")
    if output in (aware_root, checkpoint) or any(
        output in path.parents or path in output.parents
        for path in (aware_root, checkpoint)):
        raise ValueError("Output must be separate from inputs")

    aware_path = aware_root if aware_root.is_file() else aware_root / "dataset.jsonl"
    checkpoint_metadata = read_record(checkpoint / "metadata.json")
    if checkpoint_metadata.get("schema") != "trajectory-flow-checkpoint-v1":
        raise ValueError("Expected a completed trajectory-flow checkpoint")
    sampled, total_groups = _sample_test_rows(
        aware_path, checkpoint_metadata, test_groups, seed, trusted=trusted_aware)
    weights_sha256 = checkpoint_metadata["weights_sha256"]
    model = load_flow_checkpoint(checkpoint, expected_sha256=weights_sha256)
    bank_rows, calibration_rows, evaluation_rows = _partition_rows(sampled, seed)
    aware = {row["augmentation"]["source_target_id"]: row for row in sampled}
    dataset_id = checkpoint_metadata["dataset_id"]
    fitted = set(checkpoint_metadata.get("fit_groups") or ())
    fitted.update(checkpoint_metadata.get("validation_groups") or ())
    if any(row["group_id"] in fitted or f"{dataset_id}:{row['group_id']}" in fitted
           for row in aware.values()):
        raise ValueError("Test group leaked into checkpoint fit or validation")

    radius = float(sampled[0]["vehicle"]["footprint_radius"])
    examples = {}
    for row in tqdm(sampled, desc="Generating paired paths", unit="scene"):
        key = row["augmentation"]["source_target_id"]
        if float(row["vehicle"]["footprint_radius"]) != radius:
            raise ValueError("Selected targets have inconsistent vehicle footprint")
        context, aware_path, track_record = context_from_target(
            row, model.architecture.horizon, model.architecture.dt, dataset_id)
        if track_record != model.architecture.track:
            raise ValueError("Paired scene track differs from frozen model geometry")
        guidance = row["guidance"]
        expected_guidance = model.guidance.get(guidance["name"])
        if expected_guidance is None or dict(expected_guidance) != {
                name: guidance[name] for name in ("side", "speed_scale", "obstacle_index")
        }:
            raise ValueError("Paired guidance is absent from frozen model")
        blind_path = _dstar_reference(
            Scene.from_record(row["observation"]), context.horizon, context.dt)
        paths = (aware_path, blind_path)
        clearances = [minimum_clearance(path, context.obstacles, radius) for path in paths]
        if clearances[0] < 0:
            raise ValueError("Validated obstacle-aware trajectory collides")
        examples[key] = (context, guidance["name"], track_record,
                         paths, clearances, [_feature(path, context) for path in paths])

    bank_features = {False: [], True: []}
    bank_source_ids = {False: [], True: []}
    for row in tqdm(bank_rows, desc="Building paired banks", unit="scene"):
        key = row["augmentation"]["source_target_id"]
        _, _, _, _, clearances, features = examples[key]
        bank_features[False].append(features[0])
        bank_source_ids[False].append(key)
        if clearances[1] < 0:
            bank_features[True].append(features[1])
            bank_source_ids[True].append(key)
    if not bank_features[False] or not bank_features[True]:
        raise ValueError("Reference bank needs physically noncolliding and colliding paths")
    safe_bank = np.stack(bank_features[False])
    unsafe_bank = np.stack(bank_features[True])

    calibration_scores = {False: [], True: []}
    safe_calibration_unsafe_scores = []
    for row in tqdm(calibration_rows, desc="Calibrating thresholds", unit="scene"):
        key = row["augmentation"]["source_target_id"]
        _, _, _, _, clearances, features = examples[key]
        # One group contributes at most one score to each class quantile.
        by_class = {False: [], True: []}
        safe_unsafe_scores = []
        for clearance, feature in zip(clearances, features, strict=True):
            d_safe, d_unsafe = _score(feature, safe_bank, unsafe_bank)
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
        raise ValueError("Calibration yielded nonfinite thresholds")

    rows, labels, risk_scores = [], [], []
    status_counts = Counter()
    for row in tqdm(evaluation_rows, desc="Detecting and repairing", unit="pair"):
        key = row["augmentation"]["source_target_id"]
        context, guidance, track_record, paths, clearances, features = examples[key]
        track = track_for(TrackSpec(**track_record))
        sampler_seed = int(digest({"seed": seed, "group": key})[:8], 16)
        pair = []
        for source, path, clearance, feature in zip(
                ("aware", "blind"), paths, clearances, features, strict=True):
            d_safe, d_unsafe = _score(feature, safe_bank, unsafe_bank)
            flagged = _flag(d_safe, d_unsafe, r_safe, r_unsafe)
            pair.append((source, path, clearance, d_safe, d_unsafe, flagged))
        replacement, repair_error = None, None
        if any(item[5] for item in pair):
            try:
                replacement = run_flow_sampling(
                    model, context, guidance, seed=sampler_seed,
                    steps=sampler_steps, solver=sampler_solver).reference
                _feature(replacement, context)
            except (ValueError, RuntimeError, ArithmeticError) as error:
                repair_error = str(error)[:200]
        for source, path, clearance, d_safe, d_unsafe, flagged in pair:
            collision = bool(clearance < 0)
            labels.append(collision)
            risk_scores.append(d_safe - d_unsafe)
            result = replacement if flagged and replacement is not None else path
            status = ("repair_failed" if flagged and replacement is None else
                      "replaced_by_flow_sample" if flagged else "not_flagged")
            result_clearance = minimum_clearance(result, context.obstacles, radius)
            result_track_clearance = float(np.min(track.boundary_clearance(result, radius)))
            status_counts[status] += 1
            rows.append({
                "source_target_id": key, "group_id": row["group_id"],
                "source": source, "collision": collision,
                "minimum_obstacle_clearance_m": float(clearance),
                "d_safe": d_safe, "d_unsafe": d_unsafe,
                "collision_risk_score": d_safe - d_unsafe, "flagged": flagged,
                "repair_status": status,
                "after_minimum_obstacle_clearance_m": float(result_clearance),
                "after_collision": bool(result_clearance < 0),
                "after_minimum_track_clearance_m": result_track_clearance,
                "sampler_seed": sampler_seed if flagged else None,
                "repair_error": repair_error if flagged else None,
            })
    if len(set(labels)) != 2:
        raise ValueError("AUROC requires both collision classes in held-out evaluation")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        write_json(staging / "partitions.json", {
            "schema": "paired-trajectory-partitions-v2",
            "reference": [row["augmentation"]["source_target_id"] for row in bank_rows],
            "calibration": [row["augmentation"]["source_target_id"]
                            for row in calibration_rows],
            "evaluation": [row["augmentation"]["source_target_id"]
                           for row in evaluation_rows],
        })
        np.savez_compressed(
            staging / "detector.npz", safe_references=safe_bank,
            unsafe_references=unsafe_bank,
            safe_source_ids=np.asarray(bank_source_ids[False], dtype="U"),
            unsafe_source_ids=np.asarray(bank_source_ids[True], dtype="U"),
            r_safe=np.float64(r_safe), r_unsafe=np.float64(r_unsafe),
        )
        publish_jsonl(staging / "trajectories.jsonl", rows)
        summary = {
            "schema": "paired-trajectory-detection-repair-v2",
            "status": "complete", "aware_dataset_id": dataset_id,
            "aware_dataset_sha256": checkpoint_metadata["expert_manifest_sha256"],
            "aware_dataset_sha256_verified": not trusted_aware,
            "trusted_aware": trusted_aware,
            "blind_path": "track.reference or centerline_reference; obstacle list ignored",
            "blind_generation": "on demand from each selected original aware test scene",
            "checkpoint_weights_sha256": weights_sha256,
            "seed": seed, "available_original_test_groups": total_groups,
            "sampled_test_groups": test_groups,
            "development_groups": len(bank_rows) + len(calibration_rows),
            "evaluation_pool_groups": len(evaluation_rows),
            "reference_groups": len(bank_rows), "calibration_groups": len(calibration_rows),
            "evaluation_groups": len(evaluation_rows), "evaluation_trajectories": len(rows),
            "reference_noncolliding": len(safe_bank), "reference_colliding": len(unsafe_bank),
            "calibration_noncolliding_groups": len(calibration_scores[False]),
            "calibration_colliding_groups": len(calibration_scores[True]),
            "alpha": alpha, "r_safe": r_safe, "r_unsafe": r_unsafe,
            "r_unsafe_uncapped": r_unsafe_uncapped,
            "unsafe_fpr_cap": unsafe_fpr_cap, "unsafe_cap_rank": unsafe_cap_rank,
            "calibration_unsafe_clause_safe_groups": len(safe_calibration_unsafe_scores),
            "calibration_unsafe_clause_false_positive_groups": sum(
                score <= r_unsafe for score in safe_calibration_unsafe_scores),
            "rule": "flag when nearest noncolliding RMS > r_safe or nearest colliding RMS <= r_unsafe",
            "risk_score": "nearest noncolliding RMS minus nearest colliding RMS; larger means more collision-like",
            "label": "minimum swept obstacle-surface clearance < 0 m, for either source",
            "detection_auroc_collision": float(roc_auc_score(labels, risk_scores)),
            "collision_count": int(sum(labels)), "flagged_count": sum(row["flagged"] for row in rows),
            "detection_true_positive_count": sum(row["collision"] and row["flagged"] for row in rows),
            "detection_false_positive_count": sum(not row["collision"] and row["flagged"] for row in rows),
            "detection_false_negative_count": sum(row["collision"] and not row["flagged"] for row in rows),
            "repair_status_counts": dict(status_counts),
            "before_collision_count": int(sum(labels)),
            "after_collision_count": sum(row["after_collision"] for row in rows),
            "before_mean_obstacle_clearance_m": float(np.mean(
                [row["minimum_obstacle_clearance_m"] for row in rows])),
            "after_mean_obstacle_clearance_m": float(np.mean(
                [row["after_minimum_obstacle_clearance_m"] for row in rows])),
            "flagged_before_collision_count": sum(row["collision"] for row in rows if row["flagged"]),
            "flagged_after_collision_count": sum(row["after_collision"] for row in rows if row["flagged"]),
            "by_source": {
                source: {
                    "trajectories": sum(row["source"] == source for row in rows),
                    "before_collisions": sum(row["collision"] for row in rows if row["source"] == source),
                    "after_collisions": sum(row["after_collision"] for row in rows if row["source"] == source),
                    "flagged": sum(row["flagged"] for row in rows if row["source"] == source),
                }
                for source in ("aware", "blind")
            },
            "sampler": {"solver": sampler_solver, "steps": sampler_steps,
                        "repair": "fixed-seed model-conditioned replacement for every flagged input"},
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


def run_anchor_repair(comparison: Path, checkpoint: Path, output: Path, *,
                      trusted_sha256: str, configuration: str, repair_seed: int,
                      threads: int = 4) -> dict:
    """Try one independent flow replacement per flagged comparison path."""
    if (configuration not in {"fixed", "pair_mean", "leace"}
            or type(repair_seed) is not int or not 0 <= repair_seed < 2**32
            or type(threads) is not int or not 1 <= threads <= 32):
        raise ValueError("Invalid anchor repair settings")
    comparison, checkpoint, output = (path.resolve() for path in (comparison, checkpoint, output))
    if (output.exists() or output in (comparison, checkpoint)
            or output in comparison.parents or comparison in output.parents
            or output in checkpoint.parents or checkpoint in output.parents):
        raise ValueError("Repair output must be new and separate from inputs")
    status = read_record(comparison / "status.json")
    if status.get("status") != "complete":
        raise ValueError("Anchor comparison must be complete before repair")
    experiment = read_record(comparison / "experiment.json")
    reference = read_record(comparison / "reference.json")
    sampling = read_record(comparison / "final_test" / "sampling.json")
    thresholds = read_record(comparison / configuration / "calibration.json")
    frozen_thresholds = read_record(comparison / "calibration.json")[configuration]
    settings = experiment["config"]
    suite = relocate_path(settings["suite"])
    config_path = relocate_path(settings["config"])
    samples_path = comparison / "final_test" / "samples.jsonl"
    decisions_path = comparison / configuration / "test_decisions.jsonl"
    decisions_sha = calculate_file_sha256(decisions_path)
    scenes_path = suite / "final_test" / "scenes.jsonl"
    suite_summary = read_record(suite / "summary.json")
    checkpoint_metadata = read_record(checkpoint / "metadata.json")
    count = sampling.get("count")
    if (experiment.get("schema") != "trajectory-anchor-comparison-v1"
            or reference.get("schema") != "trajectory-adaptive-reference-v1"
            or reference.get("feature") != "trajectory_signature"
            or relocate_path(settings["checkpoint"]) != checkpoint
            or settings["sha256"] != trusted_sha256 or reference["checkpoint_sha256"] != trusted_sha256
            or reference["checkpoint_metadata_sha256"] != calculate_file_sha256(checkpoint / "metadata.json")
            or reference["config_sha256"] != calculate_file_sha256(config_path)
            or reference["suite_summary_sha256"] != calculate_file_sha256(suite / "summary.json")
            or suite_summary.get("schema") != "trajectory-flow-scenario-suite-v1"
            or suite_summary.get("cross_role_duplicate_physical_scenarios") != 0
            or suite_summary["artifacts"]["final_test"] != calculate_file_sha256(scenes_path)
            or sampling.get("scenes_sha256") != suite_summary["artifacts"]["final_test"]
            or sampling.get("samples_sha256") != calculate_file_sha256(samples_path)
            or thresholds != frozen_thresholds
            or sampling.get("role") != "final_test" or sampling.get("feature") != reference["feature"]
            or sampling.get("solver") != reference["solver"] or sampling.get("steps") != reference["steps"]
            or type(count) is not int or not 1 <= count <= 20_000
            or count != suite_summary["roles"]["final_test"]["validated_scenarios"]
            or checkpoint_metadata.get("weights_sha256") != trusted_sha256
            or repair_seed == settings["seed"]):
        raise ValueError("Anchor comparison, suite, checkpoint or repair seed differs")
    if output == suite or output in suite.parents or suite in output.parents:
        raise ValueError("Repair output must be separate from the scenario suite")
    config, config_settings = read_configuration(config_path)
    guidance = {item.name: item for item in config.guidance}
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        model = load_flow_checkpoint(checkpoint, expected_sha256=trusted_sha256, device="cpu")
        if (model.revision != reference["model_revision"]
                or model.architecture.track != asdict(TrackSpec(**config_settings["track"]))
                or model.architecture.horizon != config.planner.horizon
                or not np.isclose(model.architecture.dt, config.planner.dt, atol=1e-12, rtol=0)
                or any(dict(model.guidance[g.name]) != {
                    "side": g.side, "speed_scale": g.speed_scale, "obstacle_index": g.obstacle_index,
                } for g in config.guidance)):
            raise ValueError("Repair model differs from comparison geometry")
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
        try:
            records, counts, seen = [], Counter(), set()
            sources = zip(iter_records(scenes_path), iter_records(samples_path),
                          iter_records(decisions_path), strict=True)
            for index, (scene_row, sample, decision) in enumerate(
                    tqdm(sources, total=count, desc="Repairing anchor decisions", unit="scene")):
                scenario_id = scene_row["scenario_id"]
                scene = Scene.from_record(scene_row["observation"])
                name = scene_row["guidance"]
                if (index >= count or scenario_id in seen
                        or scenario_id != sample["scenario_id"] or scenario_id != decision["scenario_id"]
                        or scene_row["group_id"] != sample["group_id"] or name != sample["guidance"]
                        or name not in guidance or sample["label"] != decision["label"]
                        or sample["label"] not in {"safe", "unsafe"}
                        or scene_row["physical_fingerprint"] != physical_fingerprint(scene_row["observation"], name)
                        or sample["physical_fingerprint"] != scene_row["physical_fingerprint"]
                        or scene.track is None or asdict(scene.track) != model.architecture.track):
                    raise ValueError("Repair scene, sample or decision identity differs")
                seen.add(scenario_id)
                before_path = np.asarray(sample["generated_trajectory"], dtype=np.float64)
                before = label_generated_reference(scene, guidance[name], config, before_path)
                if (before["label"] != sample["label"]
                        or before["validation"]["valid"] is not sample["validation"]["valid"]):
                    raise ValueError("Saved path physical label differs from validator")
                ds, du = decision["d_safe"], decision["d_unsafe"]
                if (not np.isfinite([ds, du]).all() or min(ds, du) < 0
                        or type(decision["safe_flag"]) is not bool
                        or type(decision["unsafe_flag"]) is not bool
                        or type(decision["flagged"]) is not bool
                        or decision["safe_flag"] != (ds > thresholds["r_safe"])
                        or decision["unsafe_flag"] != (du <= thresholds["r_unsafe"])
                        or decision["flagged"] != (decision["safe_flag"] or decision["unsafe_flag"])):
                    raise ValueError("Repair decision differs from frozen calibration")
                after_path, after = before_path, before
                candidate_path, candidate, error, seed = None, None, None, None
                repair_status = "not_flagged"
                if decision["flagged"]:
                    seed = int(np.random.SeedSequence(repair_seed, spawn_key=(index,)).generate_state(1)[0])
                    if seed == sample["seed"]:
                        raise ValueError("Repair seed repeats the original sample")
                    try:
                        candidate_path = run_flow_sampling(
                            model, context_from_scene(scene, config), name, seed=seed,
                            steps=reference["steps"], solver=reference["solver"],
                        ).reference
                        candidate = label_generated_reference(scene, guidance[name], config, candidate_path)
                    except (ValueError, FloatingPointError, OverflowError, RuntimeError) as failure:
                        candidate_path = None
                        error = str(failure)[:200]
                        repair_status = "repair_failed"
                    else:
                        repair_status = "repaired" if candidate["label"] == "safe" else "candidate_unsafe"
                        if repair_status == "repaired":
                            after_path, after = candidate_path, candidate
                counts[repair_status] += 1
                counts[f"before_{before['label']}"] += 1
                counts[f"after_{after['label']}"] += 1
                if decision["flagged"]:
                    counts[f"flagged_before_{before['label']}"] += 1
                    counts[f"flagged_after_{after['label']}"] += 1
                records.append({
                    "scenario_id": scenario_id, "guidance": name, "flagged": decision["flagged"],
                    "safe_flag": decision["safe_flag"], "unsafe_flag": decision["unsafe_flag"],
                    "d_safe": ds, "d_unsafe": du, "before_label": before["label"],
                    "after_label": after["label"], "repair_status": repair_status,
                    "original_seed": sample["seed"], "repair_seed": seed,
                    "before_safety_score": before["safety_score"],
                    "after_safety_score": after["safety_score"],
                    "before_minimum_obstacle_clearance_m": before["minimum_obstacle_clearance_m"],
                    "after_minimum_obstacle_clearance_m": after["minimum_obstacle_clearance_m"],
                    "candidate_label": None if candidate is None else candidate["label"],
                    "candidate_trajectory": None if candidate_path is None else candidate_path,
                    "after_trajectory": after_path, "repair_error": error,
                })
            if len(records) != count:
                raise ValueError("Repair decisions or samples are incomplete")
            model.assert_frozen()
            if (calculate_file_sha256(scenes_path) != sampling["scenes_sha256"]
                    or calculate_file_sha256(samples_path) != sampling["samples_sha256"]
                    or calculate_file_sha256(decisions_path) != decisions_sha):
                raise ValueError("Repair source artifacts changed during execution")
            publish_jsonl(staging / "trajectories.jsonl", records)
            report = {
                "schema": "trajectory-anchor-repair-v1", "status": "complete",
                "configuration": configuration, "comparison": str(comparison),
                "comparison_experiment_sha256": calculate_file_sha256(comparison / "experiment.json"),
                "comparison_reference_sha256": calculate_file_sha256(comparison / "reference.json"),
                "comparison_decisions_sha256": decisions_sha,
                "comparison_samples_sha256": sampling["samples_sha256"],
                "checkpoint_sha256": trusted_sha256, "suite_scenes_sha256": sampling["scenes_sha256"],
                "repair_seed": repair_seed, "solver": reference["solver"], "steps": reference["steps"],
                "count": count, "counts": dict(counts),
                "replacement_policy": "one new same-context/guidance flow seed per flagged path; adopt only physically valid candidates",
                "trajectories_sha256": calculate_file_sha256(staging / "trajectories.jsonl"),
                "not_a_safety_certificate": True,
            }
            publish_record(staging / "summary.json", report)
            os.replace(staging, output)
            return report
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aware", type=Path, default=DEFAULT_AWARE)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--test-groups", type=int, default=10_000,
                        help="Total original test scenes to sample (50%% bank, 10%% calibration, 40%% evaluation)")
    parser.add_argument("--trusted-aware", action="store_true",
                        help="Trust generator-owned JSONL; skip full row validation and source checksum")
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--unsafe-fpr-cap", type=float,
                        help="Optional lower-quantile cap using safe calibration groups")
    parser.add_argument("--sampler-steps", type=int, default=16)
    parser.add_argument("--sampler-solver", choices=("euler", "heun"), default="heun")
    parser.add_argument("--anchor-comparison", type=Path,
                        help="Repair flagged final-test paths from a completed anchor comparison")
    parser.add_argument("--configuration", choices=("fixed", "pair_mean", "leace"))
    parser.add_argument("--sha256", help="Trusted anchor-comparison checkpoint weights SHA-256")
    parser.add_argument("--repair-seed", type=int, default=20270114,
                        help="Seed for the legacy reseed baseline only")
    parser.add_argument("--legacy-reseed", action="store_true",
                        help="Run the historical independent-seed replacement baseline")
    parser.add_argument("--lambda-intervals", type=int, default=10,
                        help="Number of equal intervals over the full [0,1] strength sweep")
    parser.add_argument("--anchor-field",
                        choices=("literal", "transported", "directional_leace", "directional_leace_nearest",
                                 "common_state_leace", "common_state_leace_nearest",
                                 "query_context_leace", "query_context_leace_nearest"),
                        default="transported", help="Mixed anchor drift or LEACE directional, common-state or query-context steering")
    parser.add_argument("--directional-beta", type=float, default=1.0,
                        help="Positive temperature for weighted LEACE steering only (projected Euclidean units)")
    parser.add_argument("--geometry-retrieval", choices=("off", "leace", "geometry", "hybrid", "aligned"),
                        default="off", help="Geometry ablation for directional_leace_nearest only")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.geometry_retrieval != "off" and (args.anchor_comparison is None or args.legacy_reseed):
        parser.error("Geometry retrieval requires the non-legacy anchor comparison")
    if args.anchor_comparison is not None:
        if (args.configuration is None or args.sha256 is None
                or args.checkpoint is None or args.output is None):
            parser.error("Anchor repair requires --configuration, --checkpoint, --sha256 and --output")
        if args.legacy_reseed:
            result = run_anchor_repair(
                args.anchor_comparison, args.checkpoint, args.output,
                trusted_sha256=args.sha256, configuration=args.configuration,
                repair_seed=args.repair_seed, threads=args.threads,
            )
        else:
            from backend.experiments.trajectory_flow.mixed_anchor_repair import (
                run_mixed_anchor_repair,
            )
            result = run_mixed_anchor_repair(
                args.anchor_comparison, args.checkpoint, args.output,
                trusted_sha256=args.sha256, configuration=args.configuration,
                threads=args.threads, lambda_intervals=args.lambda_intervals,
                anchor_field=args.anchor_field, directional_beta=args.directional_beta,
                geometry_retrieval=args.geometry_retrieval,
            )
        print(json.dumps(result, indent=2))
        return 0
    result = run_experiment(
        args.aware, args.checkpoint or DEFAULT_CHECKPOINT, args.output or DEFAULT_OUTPUT,
        test_groups=args.test_groups, seed=args.seed, alpha=args.alpha,
        sampler_steps=args.sampler_steps, sampler_solver=args.sampler_solver,
        unsafe_fpr_cap=args.unsafe_fpr_cap, trusted_aware=args.trusted_aware)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
