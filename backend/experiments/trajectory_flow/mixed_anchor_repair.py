"""Run the thesis-style same-seed mixed-steering experiment on frozen decisions."""

import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from backend.experiments.trajectory_flow.anchor_data import (
    iter_records,
    physical_fingerprint,
)
from backend.experiments.trajectory_flow.anchor_inputs import run_anchor_inputs
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.experiments.trajectory_flow.mixed_anchor_selection import (
    load_safe_providers,
    run_mixed_anchor_selection,
)
from backend.experiments.trajectory_flow.mixed_anchor_sweep import (
    joint_accepted,
    replay_anchor,
    run_mixed_anchor_sweep,
)
from backend.src.common.storage import (
    calculate_file_sha256,
    calculate_source_fingerprints,
    relocate_path,
    write_csv,
)
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import publish_record, read_record
from backend.src.trajectory_flow.adaptive_anchors import (
    CONFIGURATIONS,
    score_anchor_banks,
    selected_ids,
)


def _source(settings, key):
    value = settings.get(key)
    return None if value is None else relocate_path(value)


def _decision(bank, signature, configuration, thresholds, saved):
    scores = score_anchor_banks(bank, signature[None])[configuration]
    ds, du = float(scores.safe[0]), float(scores.unsafe[0])
    flags = {"safe_flag": ds > thresholds["r_safe"], "unsafe_flag": du <= thresholds["r_unsafe"],
             "flagged": not joint_accepted(ds, du, thresholds)}
    if (not np.allclose([ds, du], [saved["d_safe"], saved["d_unsafe"]], rtol=1e-8, atol=1e-8)
            or any(saved[key] is not value for key, value in flags.items())
            or any(saved[key] != value for key, value in selected_ids(bank, scores, 0).items())):
        raise ValueError("Saved detector decision or retrieved bank differs from frozen scores")
    return scores, flags["flagged"]


def run_mixed_anchor_repair(comparison: Path, checkpoint: Path, output: Path, *,
                            trusted_sha256: str, configuration: str, threads: int = 4,
                            lambda_intervals: int = 10, anchor_field: str = "transported") -> dict:
    """Freeze the original detector; evaluate every lambda including full steering.

    No calibration/test labels enter anchor selection or schedule search. All
    failure/infeasible cases remain in the denominators. Output is diagnostic
    open-loop evaluation, not a deployed trajectory or conformal certificate.
    """
    if (configuration not in CONFIGURATIONS or type(threads) is not int or not 1 <= threads <= 32
            or type(lambda_intervals) is not int or not 1 <= lambda_intervals <= 100
            or anchor_field not in {"literal", "transported"}):
        raise ValueError("Invalid mixed repair settings")
    comparison, checkpoint, output = (p.resolve() for p in (comparison, checkpoint, output))
    if read_record(comparison / "status.json")["status"] != "complete":
        raise ValueError("Anchor comparison is incomplete")
    experiment = read_record(comparison / "experiment.json")
    reference = read_record(comparison / "reference.json")
    settings = experiment["config"]
    sources = {key: _source(settings, key) for key in
               ("pairs", "suite", "config", "pair_config", "replay_cache", "nominal_safe")}
    if (experiment["schema"] != "trajectory-anchor-comparison-v1"
            or reference["schema"] != "trajectory-adaptive-reference-v1"
            or reference["feature"] != "trajectory_signature" or settings["device"] != "cpu"
            or settings["threads"] != threads or _source(settings, "checkpoint") != checkpoint
            or settings["sha256"] != trusted_sha256 or reference["checkpoint_sha256"] != trusted_sha256
            or sources["replay_cache"] is None):
        raise ValueError("Mixed repair requires a matching CPU multi-time comparison and thread count")
    if output.exists() or any(output == p or output in p.parents or p in output.parents
                              for p in (comparison, checkpoint, *sources.values()) if p is not None):
        raise ValueError("Output must be new and disjoint from all input artifacts")
    # The previous comparison recorded the source hashes of the detection stages.
    if calculate_source_fingerprints(list(experiment["implementation"])) != experiment["implementation"]:
        raise ValueError("Comparison implementation changed; regenerate detector comparison")
    thresholds = read_record(comparison / configuration / "calibration.json")
    if (thresholds != read_record(comparison / "calibration.json")[configuration]
            or not np.isfinite([thresholds["r_safe"], thresholds["r_unsafe"]]).all()
            or min(thresholds["r_safe"], thresholds["r_unsafe"]) <= 0):
        raise ValueError("Frozen threshold artifacts differ or are invalid")
    sampling = read_record(comparison / "final_test" / "sampling.json")
    scenes_path = sources["suite"] / "final_test" / "scenes.jsonl"
    samples_path = comparison / "final_test" / "samples.jsonl"
    decisions_path = comparison / configuration / "test_decisions.jsonl"
    count = sampling["count"]
    if (sampling["role"] != "final_test" or sampling["feature"] != reference["feature"]
            or sampling["steps"] != reference["steps"] or sampling["solver"] != reference["solver"]
            or sampling["signature_nodes"] != reference["signature_nodes"]
            or type(count) is not int or not 1 <= count <= 20_000
            or count * (lambda_intervals + 1) > 1_000_000):
        raise ValueError("Final-test sampling contract or sweep budget differs")
    source_paths = [scenes_path, samples_path, decisions_path, comparison / "experiment.json",
                    comparison / "reference.json", comparison / "calibration.json",
                    comparison / configuration / "calibration.json",
                    comparison / "final_test" / "sampling.json"]
    hashes = {str(path): calculate_file_sha256(path) for path in source_paths}
    if (hashes[str(scenes_path)] != sampling["scenes_sha256"]
            or hashes[str(samples_path)] != sampling["samples_sha256"]):
        raise ValueError("Final-test sources changed")
    strengths = tuple(float(x) for x in np.linspace(0, 1, lambda_intervals + 1))
    torch.set_num_threads(threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        with threadpool_limits(limits=threads):
            # Reuse the public input stage instead of reconstructing private
            # bank selection logic. It also verifies the replay and nominal bank.
            inputs = run_anchor_inputs(sources["pairs"], sources["suite"], checkpoint,
                       sources["config"], sources["pair_config"], staging,
                       trusted_sha256=trusted_sha256, feature=settings["feature"], k=settings["k"],
                       method=settings["method"], rcond=settings["rcond"], device="cpu",
                       replay_cache=sources["replay_cache"], signature_count=settings["signature_count"],
                       nominal_safe=sources["nominal_safe"])
            if (read_record(staging / "reference.json") != reference
                    or inputs.suite_counts["final_test"] != count
                    or inputs.suite_hashes["final_test"] != sampling["scenes_sha256"]):
                raise ValueError("Reconstructed frozen bank or suite differs from comparison")
            providers = load_safe_providers(sources["pairs"], sources["nominal_safe"], reference, inputs.bank)
            guidance_by_name = {g.name: g for g in inputs.config.guidance}
            counters = [Counter() for _ in strengths]
            counts, seen, physical_seen = Counter(), set(), set(inputs.reference_physical_ids)
            # Stream large results to staging, publishing only a complete run.
            with (staging / "trajectories.jsonl").open("w", encoding="utf-8") as stream:
                rows = zip(iter_records(scenes_path), iter_records(samples_path), iter_records(decisions_path), strict=True)
                for index, (scene_row, sample, saved) in enumerate(tqdm(rows, total=count, desc="Mixed anchor steering", unit="scene")):
                    sid, observation, name = scene_row["scenario_id"], scene_row["observation"], scene_row["guidance"]
                    fingerprint = physical_fingerprint(observation)
                    if (index >= count or sid in seen or fingerprint in physical_seen
                            or sid != sample["scenario_id"] or sid != saved["scenario_id"]
                            or scene_row["group_id"] != sample["group_id"] or sample["guidance"] != name
                            or sample["label"] != saved["label"] or name not in guidance_by_name
                            or scene_row["physical_fingerprint"] != physical_fingerprint(observation, name)
                            or sample["physical_fingerprint"] != scene_row["physical_fingerprint"]):
                        raise ValueError("Final-test identity or independence mismatch")
                    seen.add(sid)
                    physical_seen.add(fingerprint)
                    scene, guidance = Scene.from_record(observation), guidance_by_name[name]
                    path = np.asarray(sample["generated_trajectory"], dtype=np.float64)
                    physical = label_generated_reference(scene, guidance, inputs.config, path)
                    if physical["label"] != sample["label"]:
                        raise ValueError("Original physical label changed")
                    signature = np.asarray(sample["signature"], dtype=np.float64)
                    scores, flagged = _decision(inputs.bank, signature, configuration, thresholds, saved)
                    result = {"scenario_id": sid, "guidance": name, "original_seed": sample["seed"],
                              "flagged": flagged, "before_label": physical["label"],
                              "before_trajectory": path.tolist(), "before_safety_score": physical["safety_score"],
                              "anchor_id": None, "anchor_seed": None, "selected_strength": None,
                              "candidate_label": None, "after_label": physical["label"],
                              "after_trajectory": path.tolist(), "after_safety_score": physical["safety_score"],
                              "signature_accepted": not flagged, "repair_status": "not_flagged", "sweep": []}
                    if flagged:
                        counts["flagged"] += 1
                        if physical["label"] == "unsafe":
                            counts["flagged_unsafe"] += 1
                        record = run_mixed_anchor_selection(inputs.bank, scores, signature, providers, observation, name)
                        result["repair_status"] = "missing_compatible_anchor"
                        if record is not None:
                            result.update(anchor_id=record.sample_id, anchor_seed=record.seed)
                            anchor = replay_anchor(inputs, record)
                            sweep, chosen = run_mixed_anchor_sweep(inputs, scene, guidance, sample, anchor,
                                                         thresholds, configuration, strengths, anchor_field)
                            result.update(sweep=sweep, repair_status="repair_infeasible")
                            for counter, candidate in zip(counters, sweep, strict=True):
                                counter["evaluated"] += 1
                                counter["signature_accepted"] += int(candidate["signature_accepted"])
                                counter["physically_safe"] += int(candidate["label"] == "safe")
                                counter["both"] += int(candidate["signature_accepted"] and candidate["label"] == "safe")
                                counter["failed"] += int(candidate["error"] is not None)
                                if physical["label"] == "unsafe":
                                    counter["unsafe_to_safe"] += int(candidate["label"] == "safe")
                            if chosen is not None:
                                candidate = sweep[chosen]
                                result.update(repair_status="signature_repaired", signature_accepted=True,
                                              selected_strength=candidate["strength"], candidate_label=candidate["label"],
                                              after_label=candidate["label"], after_trajectory=candidate["trajectory"],
                                              after_safety_score=candidate["safety_score"])
                        # No acceptance means diagnostic original only, never a release.
                        counts["flagged_repaired_safe"] += int(result["signature_accepted"] and result["after_label"] == "safe")
                        counts["unsafe_repaired_safe"] += int(physical["label"] == "unsafe" and result["signature_accepted"] and result["after_label"] == "safe")
                    counts[result["repair_status"]] += 1
                    counts[f"before_{physical['label']}"] += 1
                    counts[f"after_{result['after_label']}"] += 1
                    result["diagnostic_only"] = True
                    stream.write(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
            if len(seen) != count or any(calculate_file_sha256(Path(path)) != checksum for path, checksum in hashes.items()):
                raise ValueError("Incomplete or changed repair input")
            inputs.model.assert_frozen()
            summary_rows = []
            for strength, counter in zip(strengths, counters, strict=True):
                denominator = counts["flagged"]
                summary_rows.append({"lambda": strength, "flagged_n": denominator,
                    **{key: counter[key] for key in ("evaluated", "signature_accepted", "physically_safe", "both", "failed", "unsafe_to_safe")},
                    "missing_anchor": denominator - counter["evaluated"],
                    "signature_acceptance_rate": counter["signature_accepted"] / denominator if denominator else None,
                    "physical_safe_rate": counter["physically_safe"] / denominator if denominator else None,
                    "unsafe_to_safe_rate": counter["unsafe_to_safe"] / counts["flagged_unsafe"] if counts["flagged_unsafe"] else None})
            write_csv(staging / "lambda_sweep.csv", summary_rows)
            report = {"schema": "trajectory-mixed-anchor-repair-v1", "status": "complete",
                      "base_commit": "dd8af5ef5c6980c87a38a3d5a916147f6c29c49d",
                      "configuration": configuration, "comparison": str(comparison),
                      "checkpoint_sha256": trusted_sha256, "source_sha256": hashes,
                      "implementation": calculate_source_fingerprints([
                          "backend/experiments/trajectory_flow/mixed_anchor_repair.py",
                          "backend/experiments/trajectory_flow/mixed_anchor_selection.py",
                          "backend/experiments/trajectory_flow/mixed_anchor_sweep.py",
                          "backend/src/trajectory_flow/mixed_steering.py"]),
                      "anchor_field": anchor_field, "strengths": strengths, "threads": threads,
                      "solver": inputs.solver, "steps": inputs.steps, "count": count, "counts": dict(counts),
                      "selection": "nearest compatible retrieved safe anchor; minimum signature-accepted constant strength",
                      "seed_policy": "same original seed for every strength; anchor seed only defines anchor transport",
                      "trajectories_sha256": calculate_file_sha256(staging / "trajectories.jsonl"),
                      "sweep_sha256": calculate_file_sha256(staging / "lambda_sweep.csv"),
                      "not_a_safety_certificate": True}
            publish_record(staging / "summary.json", report)
            os.replace(staging, output)
            return report
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
