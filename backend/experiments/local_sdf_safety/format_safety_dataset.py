"""Produce immutable cohorts; no probe evaluation or detector fitting occurs here."""

import hashlib
import json
import os
import platform
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
import scipy

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.sample_safety_pairs import (
    Generation,
    Sampler,
    confirm_reference_pair,
    generate_model_reference,
    run_pair_search,
)
from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.trajectory_flow.generate_local_scenes import (
    run_local_scene_generation,
)
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig

SPLITS = ("reference", "calibration", "paired_test", "generalization_test")
SCHEMA = "local-sdf-safety-v1"


def _context_record(generation):
    scene = generation.scene
    return {"scene_id": generation.scene_id, "geometry_id": scene.geometry_id,
            "scenario": scene.scenario, "origin": list(scene.frame.origin), "heading": scene.frame.heading,
            "polygon": scene.polygon.tolist(), "circles": scene.circles.tolist(),
            "goal": scene.goal.tolist(), "speed": scene.speed,
            "sdf": None if generation.sdf is None else generation.sdf.tolist()}


def _generation_record(generation):
    return {"seed": generation.seed, "guidance": "nominal", "scene_id": generation.scene_id,
            "trajectory": None if generation.path is None else generation.path.tolist(), **generation.report}


def seed_diagnostics(generations: list[Generation]) -> dict:
    """Empirical ambiguity at exactly the same conditioning, not measured detector error."""
    labels = Counter(g.report["label"] for g in generations)
    s, u = labels["safe"], labels["unsafe"]
    dynamic = [g.report["dynamic_feasible"] for g in generations if g.diagnostics is not None]
    return {"mixed_seed_dynamic_feasibility": bool(any(dynamic) and not all(dynamic)),"mixed_seed_labels": bool(s and u), "resolved": s+u,
            "safe": s, "unsafe": u, "minimum_binary_errors": min(s,u),
            "safe_false_positives_if_all_unsafe_flagged": s if u else 0,
            "unsafe_false_negatives_if_no_safe_flagged": u if s else 0}


def _summary(values):
    return (dict(zip(("min", "p05", "median", "p95", "max"),
                     np.quantile(values, [0,.05,.5,.95,1]).tolist(), strict=True)) if values else None)


def run_safety_dataset_generation(config: LocalDatasetConfig, settings: SafetySettings,
                                  forbidden_geometries: set[str], model_identity: dict,
                                  sampler: Sampler, output: Path,
                                  progress: Callable[[dict], None] | None = None) -> dict:
    """Stage owns a fresh directory, publishes even insufficient pair yield as incomplete.

    Pair budgets are per assigned scenario quota; representative scenes never get
    replaced based on model output or class. All geometry families are reserved
    before perturbing or sampling the model. The injected sampler is the only
    inference boundary (production CLI uses the checked, frozen model).
    """
    if config.dataset.experiment_mode == "wide_detour" and config.dataset.curvature != (0., 0.):
        raise ValueError("Curved wide-detour scenes require the independent experiment")
    if output.exists():
        raise ValueError("Safety dataset output must not exist")
    output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=".safety-", dir=output.parent))
    used = set(forbidden_geometries)
    reserved_records = {}
    sizes = dict(zip(SPLITS, (settings.reference_pairs, settings.calibration_scenes,
                             settings.paired_test_pairs, settings.generalization_scenes), strict=True))
    stats, files, missing = {}, {}, {}
    remaining_candidates = settings.max_total_candidates - (
        settings.calibration_scenes + settings.generalization_scenes) * settings.seeds_per_scene
    if remaining_candidates < settings.reference_attempt_budget + settings.paired_test_reserve:
        raise ValueError("Candidate budget cannot cover one attempt in each paired split")
    try:
        for split_index, split in enumerate(SPLITS):
            paired = split in {"reference", "paired_test"}
            scenarios = tuple(s for s in config.dataset.scenarios if not paired or s != "clear")
            # The fourth stream leaves the original three streams unchanged.
            streams = np.random.SeedSequence([settings.seed, 0x53414645, split_index]).spawn(4)
            scene_rng, perturb_rng, seed_rng, confirmation_rng = map(np.random.default_rng, streams)
            confirm = split == "reference" and settings.reference_validation_seeds > 0
            attempt_budget = settings.reference_attempt_budget if confirm else settings.candidate_budget
            attempted, counts, reasons, pair_rejections, labels, failures = (Counter() for _ in range(6))
            metrics = {name: [] for name in ("scene_distance_m", "cross_clearance_lower_m", "improvement_lower_m",
                                            "trajectory_separation_m", "safe_detour_m",
                                            "clearance_lower_m", "clearance_upper_m")}
            ambiguity, candidate_labels, primary_labels = Counter(), Counter(), Counter()
            confirmation_totals = Counter()
            obstacle_counts, turns = Counter(), Counter()
            total_candidates = total_generations = cross_margin = 0
            completed = 0
            file = root / f"{split}.jsonl"
            with file.open("w", encoding="utf-8", newline="\n") as stream:
                for slot in range(sizes[split]):
                    scenario = scenarios[slot % len(scenarios)]
                    limit = settings.max_total_candidates // attempt_budget if paired else 1
                    if confirm:
                        limit = min(limit, settings.pair_attempts_per_target)
                    for attempt in range(limit):
                        reserved_for_test = settings.paired_test_reserve if split == "reference" else 0
                        if paired and remaining_candidates < attempt_budget + reserved_for_test:
                            break
                        attempted[scenario] += 1
                        base_id = f"{split}-{slot:06d}-{attempt:04d}"
                        scene = run_local_scene_generation(scene_rng, scenario, config.dataset,
                                                           int(scene_rng.choice([-1, 1])))
                        # Collision with any previously reserved geometry (including
                        # failed attempts) is a hard provenance failure, never reuse.
                        if scene.geometry_id in used:
                            raise ValueError("Geometry identity reused across base scenes or training data")
                        used.add(scene.geometry_id)
                        reserved_records[scene.geometry_id] = {"split": split, "base_id": base_id, "scenario": scenario}
                        seeds = seed_rng.choice(2**32, size=1 if paired else settings.seeds_per_scene,
                                                replace=False).tolist()
                        if paired:
                            remaining_candidates -= settings.candidate_budget
                            strong = split == "reference" and settings.reference_pair_order == "mixed" and slot % 2 == 0
                            pair, search = run_pair_search(scene, base_id, int(seeds[0]), perturb_rng,
                                                          config, settings, sampler, strong=strong)
                            total_candidates += search["attempts"]
                            total_generations += search["generations"]
                            reasons.update(search["reasons"])
                            candidate_labels.update(search.get("candidate_labels", {}))
                            pair_rejections.update(search.get("pair_rejections", {}))
                            if pair is None:
                                continue
                            validation = None
                            if confirm:
                                remaining_candidates -= 2 * settings.reference_validation_seeds
                                safe_runs, unsafe_runs, evidence = confirm_reference_pair(
                                    pair, base_id, confirmation_rng, config, settings, sampler)
                                confirmation_totals.update(evidence)
                                confirmation_totals["seed_pairs"] += len(safe_runs)
                                confirmation_totals["screened_pairs"] += 1
                                total_candidates += len(safe_runs) + len(unsafe_runs)
                                total_generations += len(safe_runs) + len(unsafe_runs)
                                for g in (*safe_runs, *unsafe_runs):
                                    candidate_labels[g.report["label"]] += 1
                                    reasons.update(g.report["failure_types"])
                                if evidence["paired_success"] / settings.reference_validation_seeds < settings.reference_min_success_rate:
                                    pair_rejections["reference_seed_contrast_failed"] += 1
                                    continue
                                validation = {"safe": [_generation_record(g) for g in safe_runs],
                                              "unsafe": [_generation_record(g) for g in unsafe_runs],
                                              "counts": evidence}
                            s, u, compatibility = pair
                            record = {"base_id": base_id, "pair_id": base_id, "geometry_id": scene.geometry_id,
                                      "scenario": scenario, "split": split, "base_circles": scene.circles.tolist(),
                                      "safe": {"context": _context_record(s), "generation": _generation_record(s)},
                                      "unsafe": {"context": _context_record(u), "generation": _generation_record(u)},
                                      "compatibility": compatibility, "search": search}
                            generations = [s,u]
                            if validation is not None:
                                record["reference_validation"] = validation
                                generations.extend(safe_runs + unsafe_runs)
                            if split == "reference" and (confirm or settings.reference_pair_order == "mixed"):
                                record["search"]["pair_order"] = "strong" if strong else "nearest"
                            cross_margin += int(compatibility["cross_margin_met"])
                            for name in ("scene_distance_m", "cross_clearance_lower_m", "improvement_lower_m",
                                         "trajectory_separation_m", "safe_detour_m"):
                                metrics[name].append(compatibility[name])
                        else:
                            first = generate_model_reference(scene, base_id, int(seeds[0]), config, settings, sampler)
                            generations = [first] + [generate_model_reference(scene, base_id, int(seed), config, settings, sampler,
                                                               sdf=first.sdf) for seed in seeds[1:]]
                            total_candidates += len(generations)
                            total_generations += len(generations)
                            primary_labels[first.report["label"]] += 1
                            diagnostic = seed_diagnostics(generations)
                            ambiguity.update(diagnostic)
                            record = {"base_id": base_id, "geometry_id": scene.geometry_id,
                                      "scenario": scenario, "split": split, "context": _context_record(first),
                                      "primary": _generation_record(first),
                                      "seed_replicates": [_generation_record(g) for g in generations[1:]],
                                      "seed_diagnostics": diagnostic}
                        # Count each distinct exported condition, not repeated seeds.
                        for g in generations[:2] if paired else generations[:1]:
                            obstacle_counts[len(g.scene.circles)] += 1
                            middle = len(g.scene.polygon) // 2
                            center = (g.scene.polygon[:middle] + g.scene.polygon[middle:][::-1]) / 2
                            first_segment, last_segment = center[1] - center[0], center[-1] - center[-2]
                            bend = first_segment[0]*last_segment[1] - first_segment[1]*last_segment[0]
                            turns["straight" if abs(bend) < 1e-10 else "left" if bend > 0 else "right"] += 1
                        for g in generations:
                            labels[g.report["label"]] += 1
                            failures.update(g.report["failure_types"])
                            for name in ("clearance_lower_m", "clearance_upper_m"):
                                if name in g.report:
                                    metrics[name].append(g.report[name])
                        stream.write(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")
                        counts[scenario] += 1
                        completed += 1
                        if progress is not None:
                            progress({"stage": "slot", "split": split, "scenario": scenario,
                                      "completed": completed, "total": sizes[split],
                                      "attempt": attempt + 1, "attempt_limit": limit,
                                      "candidate_attempts": total_candidates,
                                      "candidate_generations": total_generations})
                        break
            if completed != sizes[split]:
                missing[split] = sizes[split] - completed
            stats[split] = {"requested": sizes[split], "completed": completed,
                            "scenario_counts": dict(counts), "base_scene_attempts": dict(attempted),
                            "obstacle_count_distribution": dict(obstacle_counts), "road_turn_counts": dict(turns),
                            "rejected_base_scenes": sum(attempted.values()) - completed,
                            "scene_rejection_rate": (sum(attempted.values()) - completed) / max(1,sum(attempted.values())),
                            "candidate_attempts": total_candidates, "candidate_generations": total_generations,
                            "candidate_not_exported_fraction": (1 - 2*completed*(1 + (settings.reference_validation_seeds if confirm else 0)) / max(1,total_candidates)) if paired else None,
                            "candidate_failure_types": dict(reasons), "candidate_labels": dict(candidate_labels),
                            "primary_labels": dict(primary_labels), "pair_rejections": dict(pair_rejections),
                            "exported_labels_including_replicates": dict(labels), "exported_failure_types": dict(failures),
                            "cross_margin_pairs": cross_margin, "distributions": {k: _summary(v) for k,v in metrics.items()},
                            "seed_diagnostics": dict(ambiguity),
                            "mixed_seed_scene_fraction": ambiguity["mixed_seed_labels"] / max(1,completed) if not paired else None,
                            "empirical_identical_condition_error_floor": ambiguity["minimum_binary_errors"] / ambiguity["resolved"] if not paired and ambiguity["resolved"] else None,
                            "primary_both_clearance_classes_present": bool(primary_labels["safe"] and primary_labels["unsafe"]) if not paired else None,
                            "primary_unresolved": primary_labels["indeterminate"] + primary_labels["unavailable"] if not paired else None}
            if confirm:
                stats[split]["reference_confirmation"] = dict(confirmation_totals)
            files[file.name] = calculate_file_sha256(file)
        # Save attempted identities, including rejected groups, so overlap audits
        # do not accidentally exclude unsuccessful searches.
        reserved = root / "geometry_ids.json"
        write_json(reserved, reserved_records)
        files[reserved.name] = calculate_file_sha256(reserved)
        dataset_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        metadata = {"schema": SCHEMA, "status": "insufficient_pair_yield" if missing else "complete",
                    "dataset_id": dataset_id, "missing": missing, "settings": asdict(settings),
                    "nominal_config": asdict(config), "model": model_identity, "files": files,
                    "training_geometry_ids_sha256": hashlib.sha256(json.dumps(sorted(forbidden_geometries)).encode()).hexdigest(),
                    "statistics": stats, "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
                    "label_semantics": "clearance only; dynamic failures separately retained; unresolved bounds are indeterminate",
                    "primary_policy": "one independently seeded primary generation per representative base; replicates diagnostics only",
                    "pair_policy": ("same seed, differing SDF; full cross margin, maximum trajectory separation, minimum scene distance"
                                    if settings.minimum_trajectory_separation_m > 0 else
                                    "same seed, differing raster conditioning; prefer full cross margin then configured reference order or minimum scene distance"),
                    "reference_confirmation_policy": "fresh shared seeds; joint own-scene margins, cross safe margin and improvement; all attempts count" if settings.reference_validation_seeds else None}
        write_json(root / "metadata.json", metadata)
        if output.exists():
            raise ValueError("Output appeared during generation")
        os.rename(root, output)
        return metadata
    finally:
        if root.exists():
            shutil.rmtree(root)
