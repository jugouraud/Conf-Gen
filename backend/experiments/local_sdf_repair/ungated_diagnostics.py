"""H1: integrate a fixed directional strength grid without signature rejection."""

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from backend.experiments.local_sdf_detection.prepare_detection import probe_signature
from backend.experiments.local_sdf_repair.repair_field import (
    RepairedField,
    detector_scores,
    select_correction,
)
from backend.experiments.local_sdf_safety.read_safety_dataset import (
    restore_condition,
    restore_scene,
)
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.src.codre.build_steering_schedules import build_constant_steering_schedule
from backend.src.codre.select_anchors import score_anchor_banks
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.sample import run_flow_sampling

STRENGTHS = (0., .25, .5, .75, 1.)


def directional_field(detector, signature: np.ndarray, strength: float):
    scores = score_anchor_banks(detector.inputs.bank, signature[None])["leace"]
    correction = select_correction(detector, signature, scores, mode="directional_leace", repair_k=1, beta=1.)
    return RepairedField(detector.inputs.model, correction, build_constant_steering_schedule(strength)), correction


def summarize_strength(rows: list[dict]) -> dict:
    safe = [r for r in rows if r["original"]["label"] == "safe"]
    unsafe = [r for r in rows if r["original"]["label"] == "unsafe"]
    pairs = [(r["signature_improvement"], r["clearance_improvement_m"])
             for r in rows if r.get("clearance_improvement_m") is not None]
    rho = None
    if pairs:
        a, b = np.asarray(pairs).T
        if np.ptp(a) and np.ptp(b):
            rho = float(spearmanr(a, b).statistic)
    return {"n": len(rows), "original_safe_n": len(safe), "original_unsafe_n": len(unsafe),
            "collision_n": sum(r["physical"]["label"] == "unsafe" for r in rows),
            "feasible_safe_n": sum(r["physical"]["label"] == "safe" and r["physical"]["dynamic_feasible"] for r in rows),
            "unsafe_to_safe_n": sum(r["physical"]["label"] == "safe" for r in unsafe),
            "unsafe_to_feasible_safe_n": sum(r["physical"]["label"] == "safe" and r["physical"]["dynamic_feasible"] for r in unsafe),
            "safe_to_unsafe_n": sum(r["physical"]["label"] == "unsafe" for r in safe),
            "dynamic_failure_n": sum(not r["physical"]["dynamic_feasible"] for r in rows),
            "unresolved_n": sum(r["physical"]["label"] not in {"safe", "unsafe"} for r in rows),
            "signature_clearance_spearman": rho,
            "signature_better_clearance_worse_n": sum(a > 0 and b < 0 for a, b in pairs),
            "mean_clearance_improvement_m": float(np.mean([b for _, b in pairs])) if pairs else None}


def run_ungated_diagnostics(detector, signatures: dict, safety, output: Path) -> float:
    """Every strength is evaluated; physical measurements never choose per-query schedules."""
    report = {}
    for split, (queries, values) in signatures.items():
        rows = []
        for index, (query, signature) in enumerate(zip(queries, values, strict=True)):
            context = restore_condition(query["context"], detector.inputs.config)
            sample_args = dict(seed=query["seed"], steps=safety.steps, solver=safety.solver)
            replay = run_flow_sampling(detector.inputs.model, context, "nominal", **sample_args).reference
            if not np.allclose(replay, query["trajectory"], rtol=0, atol=1e-5):
                raise ValueError("Diagnostic original trajectory replay mismatch")
            original_scores = detector_scores(detector, signature, "leace")
            for strength in STRENGTHS:
                field, correction = directional_field(detector, signature, strength)
                actual = probe_signature(field, context, detector.inputs.states, detector.inputs.times)
                predicted = signature+strength*(correction.target_signature-signature)
                # Algebra is a diagnostic, never an acceptance gate. Score the actual
                # field even when FP32 arithmetic disagrees with the FP64 prediction.
                path = replay if strength == 0 else run_flow_sampling(field, context, "nominal", **sample_args).reference
                _, physical = run_generated_path_validation(path, restore_scene(query["context"]), detector.inputs.config, safety)
                ds, du = detector_scores(detector, actual, "leace")
                rules = detector.thresholds["leace"]
                record = {"scene_id": query["scene_id"], "seed": query["seed"], "strength": strength,
                          "original": {k: query[k] for k in ("label", "dynamic_feasible", "clearance_lower_m")},
                          "physical": physical, "trajectory": path.tolist(), "anchor_indices": list(correction.indices),
                          "d_safe": ds, "d_unsafe": du,
                          "signature_max_abs_error": float(np.max(np.abs(actual-predicted))),
                          "signature_algebra_matches": bool(np.allclose(actual, predicted, rtol=1e-5, atol=1e-6)),
                          "signature_accepted_diagnostic_only": bool(ds <= rules["r_safe"] and du > rules["r_unsafe"]),
                          "signature_improvement": (original_scores[0]-original_scores[1])-(ds-du),
                          "clearance_improvement_m": physical.get("clearance_lower_m", query["clearance_lower_m"])-query["clearance_lower_m"]
                          if "clearance_lower_m" in physical else None}
                rows.append(record)
            if (index+1) % 10 == 0:
                print(f"Ungated {split}: {index+1}/{len(queries)} queries", flush=True)
        publish_jsonl(output / (split+"_ungated.jsonl"), rows)
        report[split] = {str(s): summarize_strength([r for r in rows if r["strength"] == s]) for s in STRENGTHS}
    # A single global policy is selected on explicitly exploratory data, then frozen.
    development = report["generalization_test"]
    chosen = max(STRENGTHS, key=lambda s: (development[str(s)]["feasible_safe_n"]-development[str(s)]["collision_n"], -s))
    report["frozen_strength"] = chosen
    report["relationship"] = "Per-strength association across queries, descriptive only; no causal safety guarantee"
    publish_record(output / "ungated_summary.json", report)
    return chosen
