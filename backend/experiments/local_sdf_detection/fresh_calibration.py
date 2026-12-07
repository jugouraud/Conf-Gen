"""H1: calibrate the frozen output policy on fresh IID scenes, then test once."""

from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_detection.diagnostic_analysis import (
    distance_margin,
    metrics,
)
from backend.experiments.local_sdf_detection.prepare_detection import probe_signature
from backend.experiments.local_sdf_repair.ungated_diagnostics import directional_field
from backend.experiments.local_sdf_safety.sample_safety_pairs import (
    generate_model_reference,
)
from backend.src.codre.calibrate_thresholds import upper_score_quantile
from backend.src.expert.storage import publish_jsonl, publish_record
from backend.src.trajectory_flow.generate_local_scenes import (
    SCENARIOS,
    run_local_scene_generation,
)
from backend.src.trajectory_flow.local_sdf_model import make_local_context
from backend.src.trajectory_flow.sample import run_flow_sampling


def candidate_score(candidate: dict, signature: np.ndarray) -> float:
    x = signature.reshape(1, -1)
    if candidate["name"] == "linear_probe":
        return float(candidate["probe"].decision_function(x)[0])
    return float(distance_margin(x, candidate["safe"], candidate["unsafe"])[0])


def calibrate_rows(rows: list[dict], alpha: float) -> dict:
    safe = [r["score"] for r in rows if r["physical"]["label"] == "safe"]
    unsafe = [-r["score"] for r in rows if r["physical"]["label"] == "unsafe"]
    qs, qu = upper_score_quantile(safe, alpha), upper_score_quantile(unsafe, alpha)
    # Persist infinite cutoffs explicitly, never turn a deficient cohort into a finite cutoff.
    return {"safe_n": len(safe), "unsafe_n": len(unsafe), "alpha": alpha,
            "safe_upper": qs if np.isfinite(qs) else None,
            "unsafe_negative_upper": qu if np.isfinite(qu) else None,
            "safe_infinite": not np.isfinite(qs), "unsafe_infinite": not np.isfinite(qu)}


def run_fresh_calibration(detector, candidate: dict, strength: float, safety,
                          forbidden: set[str], output: Path, *, seed: int, count: int) -> dict:
    """One draw per scene, no label-based replacement; unresolved labels stay visible."""
    if not 40 <= count <= 2000 or not 0 <= seed < 2**32:
        raise ValueError("Fresh cohorts require 40..2000 scenes and a uint32 seed")
    inputs, used = detector.inputs, set(forbidden)
    publish_record(output / "frozen_policy.json", {
        "detector": candidate["name"], "strength": strength, "repair_k": 1, "beta": 1.,
        "schedule": "constant", "mode": "directional_leace", "alpha": .05,
        "seed": seed, "scenes_per_split": count,
        "sampling": "IID uniform scenario mixture; independent scene and flow streams per split",
        "rule": "safe region: score<=safe_upper; unsafe region: -score<=unsafe_negative_upper; accept safe-only",
        "claim": "Class-wise coverage conditional on resolved output labels under exchangeability; no joint safe acceptance or physical safety guarantee",
    })
    all_rows = {}
    thresholds = None
    for split_index, split in enumerate(("fresh_calibration", "fresh_test")):
        scene_stream, flow_stream = np.random.SeedSequence([seed, 0x44494147, split_index]).spawn(2)
        scene_rng, flow_rng = np.random.default_rng(scene_stream), np.random.default_rng(flow_stream)
        rows = []
        for i in range(count):
            scene = run_local_scene_generation(scene_rng, str(scene_rng.choice(SCENARIOS)),
                                               inputs.config.dataset, int(scene_rng.choice([-1, 1])))
            if scene.geometry_id in used:
                raise ValueError("Fresh geometry overlaps an existing scene")
            used.add(scene.geometry_id)
            score_holder = {}

            def sampler(scene_id, scene, sdf, flow_seed):
                context = make_local_context(scene_id, scene.goal, scene.speed, sdf, inputs.config.grid,
                                             inputs.config.dataset.horizon, inputs.config.dataset.dt)
                signature = probe_signature(inputs.model, context, inputs.states, inputs.times)
                field, _ = directional_field(detector, signature, strength)
                actual = probe_signature(field, context, inputs.states, inputs.times)
                score_holder["score"] = candidate_score(candidate, actual)
                return run_flow_sampling(field, context, "nominal", seed=flow_seed,
                                         steps=safety.steps, solver=safety.solver).reference

            flow_seed = int(flow_rng.integers(0, 2**32))
            generation = generate_model_reference(scene, f"{split}-{i:06d}", flow_seed,
                                                   inputs.config, safety, sampler)
            rows.append({"scene_id": generation.scene_id, "geometry_id": scene.geometry_id,
                         "scenario": scene.scenario, "seed": flow_seed, "score": score_holder.get("score"),
                         "physical": generation.report,
                         "trajectory": None if generation.path is None else generation.path.tolist(),
                         "context": {"origin": list(scene.frame.origin), "heading": scene.frame.heading,
                                     "polygon": scene.polygon.tolist(), "circles": scene.circles.tolist(),
                                     "goal": scene.goal.tolist(), "speed": scene.speed}})
            if (i+1) % 20 == 0:
                print(f"{split}: {i+1}/{count}", flush=True)
        all_rows[split] = rows
        publish_jsonl(output / (split+".jsonl"), rows)
        if split == "fresh_calibration":
            thresholds = calibrate_rows(rows, .05)
            publish_record(output / "fresh_thresholds.json", thresholds)
    qs = np.inf if thresholds["safe_infinite"] else thresholds["safe_upper"]
    qu = np.inf if thresholds["unsafe_infinite"] else thresholds["unsafe_negative_upper"]
    rows = all_rows["fresh_test"]
    resolved = [r for r in rows if r["physical"]["label"] in {"safe", "unsafe"}]
    results = metrics([r["physical"]["label"] == "unsafe" for r in resolved], [r["score"] for r in resolved])
    for r in rows:
        r["safe_region"] = r["score"] is not None and r["score"] <= qs
        r["unsafe_region"] = r["score"] is not None and -r["score"] <= qu
        r["accepted"] = r["safe_region"] and not r["unsafe_region"]
    for label in ("safe", "unsafe"):
        selected = [r for r in rows if r["physical"]["label"] == label]
        results[label+"_n"] = len(selected)
        results[label+"_class_region_coverage"] = float(np.mean([r[label+"_region"] for r in selected])) if selected else None
        results[label+"_accepted_n"] = sum(r["accepted"] for r in selected)
    results.update(total_n=len(rows), unresolved_n=len(rows)-len(resolved),
                   overlap_n=sum(r["safe_region"] and r["unsafe_region"] for r in resolved),
                   dynamic_failure_n=sum(not r["physical"]["dynamic_feasible"] for r in rows),
                   thresholds=thresholds, strength=strength, detector=candidate["name"])
    publish_jsonl(output / "fresh_test_decisions.jsonl", rows)
    publish_record(output / "fresh_evaluation.json", results)
    return results
