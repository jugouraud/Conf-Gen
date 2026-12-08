"""Read frozen safety cohorts and reconstruct conditions for downstream algorithms."""

import hashlib
import json
from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_safety.format_safety_dataset import SCHEMA, SPLITS
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.sample_safety_pairs import (
    Generation,
    pair_path_metrics,
    reference_validation_counts,
    scene_identity,
)
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.trajectory_flow.generate_local_scenes import (
    EgoFrame,
    LocalScene,
    rasterize_sdf,
)
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig

MAX_ROW_BYTES = 8 * 1024 * 1024


def read_metadata(root: Path, *, allow_incomplete=False):
    path = root / "metadata.json"
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Safety metadata exceeds 1 MiB")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if (metadata.get("schema") != SCHEMA or metadata.get("status") not in {"complete", "insufficient_pair_yield"}
            or (metadata["status"] != "complete" and not allow_incomplete)):
        raise ValueError("Unknown or incomplete safety dataset")
    expected = {f"{name}.jsonl" for name in SPLITS} | {"geometry_ids.json"}
    files = metadata["files"]
    if set(files) != expected or any(calculate_file_sha256(root / name) != checksum
                                    for name, checksum in files.items()):
        raise ValueError("Safety artifact checksum mismatch")
    if hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() != metadata["dataset_id"]:
        raise ValueError("Safety dataset identity mismatch")
    return metadata, LocalDatasetConfig.from_record(metadata["nominal_config"])


def restore_scene(record):
    return LocalScene(EgoFrame(tuple(record["origin"]), record["heading"]),
                      np.asarray(record["polygon"], dtype=np.float64),
                      np.asarray(record["circles"], dtype=np.float64).reshape(-1, 3),
                      np.asarray(record["goal"], dtype=np.float64), record["speed"],
                      record["scenario"], record["geometry_id"], 1)


def restore_condition(record, config):
    """Use exactly the frozen raster and original nominal condition, not the trajectory."""
    from backend.src.trajectory_flow.local_sdf_model import make_local_context

    if record["sdf"] is None:
        raise ValueError("Unavailable original SDF")
    sdf = np.asarray(record["sdf"], dtype=np.float32)
    scene = restore_scene(record)
    if not np.array_equal(sdf, rasterize_sdf(scene, config.grid)):
        raise ValueError("Stored condition differs from physical scene raster")
    return make_local_context(record["scene_id"], scene.goal, scene.speed, sdf, config.grid,
                              config.dataset.horizon, config.dataset.dt)


def iter_cohort(root: Path, split: str):
    """Stream one verified-format cohort; caller first checks metadata and model identity."""
    if split not in SPLITS:
        raise ValueError("Unknown safety split")
    with (root / f"{split}.jsonl").open("rb") as stream:
        while line := stream.readline(MAX_ROW_BYTES + 1):
            if len(line) > MAX_ROW_BYTES:
                raise ValueError("Safety record exceeds 8 MiB")
            row = json.loads(line)
            if row["split"] != split:
                raise ValueError("Safety record split mismatch")
            yield row


def run_dataset_audit(root: Path, forbidden_geometries, *, allow_incomplete=False):
    """Audit frozen split membership and pair invariants without fitting any scores."""
    metadata, config = read_metadata(root, allow_incomplete=allow_incomplete)
    settings = SafetySettings(**metadata["settings"])
    reservation_path = root / "geometry_ids.json"
    if reservation_path.stat().st_size > 256 * settings.max_total_candidates + 2:
        raise ValueError("Geometry reservation exceeds configured budget")
    reserved = json.loads(reservation_path.read_text(encoding="utf-8"))
    expected_training_hash = hashlib.sha256(json.dumps(sorted(forbidden_geometries)).encode()).hexdigest()
    if (expected_training_hash != metadata["training_geometry_ids_sha256"]
            or not isinstance(reserved, dict) or set(reserved) & set(forbidden_geometries)
            or len(reserved) > settings.max_total_candidates
            or len({v["base_id"] for v in reserved.values()}) != len(reserved)
            or any(v["split"] not in SPLITS or not v["base_id"].startswith(v["split"] + "-") for v in reserved.values())):
        raise ValueError("Training or reserved geometry leakage")
    seen, seen_base = set(), set()
    counts = {}
    for split in SPLITS:
        count = 0
        for row in iter_cohort(root, split):
            family, base = row["geometry_id"], row["base_id"]
            if (family in seen or family not in reserved or base in seen_base or not base.startswith(split + "-")
                    or reserved[family] != {"split": split, "base_id": base, "scenario": row["scenario"]}):
                raise ValueError("Safety geometry/base reused or not reserved")
            seen.add(family)
            seen_base.add(base)
            validation = row.get("reference_validation")
            confirm = split == "reference" and settings.reference_validation_seeds > 0
            if confirm != (validation is not None):
                raise ValueError("Reference confirmation evidence missing or unexpected")
            if split in {"reference", "paired_test"}:
                s, u = row["safe"], row["unsafe"]
                cs, cu = s["context"], u["context"]
                gs, gu = s["generation"], u["generation"]
                if (row["pair_id"] != base or any(cs[k] != cu[k] for k in (
                        "geometry_id", "polygon", "origin", "heading", "goal", "speed", "scenario"))
                        or cs["circles"] == cu["circles"] or cs["sdf"] == cu["sdf"]
                        or gs["seed"] != gu["seed"] or gs["label"] != "safe" or gu["label"] != "unsafe"
                        or not gs["dynamic_feasible"] or not gu["dynamic_feasible"]
                        or gs["clearance_lower_m"] < settings.safe_margin
                        or gu["clearance_upper_m"] > -settings.unsafe_margin
                        or row["compatibility"]["cross_clearance_lower_m"] <= 0
                        or row["compatibility"]["improvement_lower_m"] < settings.compatibility_improvement):
                    raise ValueError("Pair consistency or compatibility invariant violated")
                original = np.asarray(row["base_circles"], dtype=float)
                for context in (cs, cu):
                    circles = np.asarray(context["circles"], dtype=float)
                    if (circles.shape != original.shape or not len(circles)
                            or np.max(np.linalg.norm(circles[:, :2] - original[:, :2], axis=1)) > settings.position_range + 1e-10
                            or np.max(np.abs(circles[:, 2] - original[:, 2])) > settings.radius_range + 1e-10):
                        raise ValueError("Pair exceeds physical perturbation budget")
                entries = [(cs, gs), (cu, gu)]
                if confirm:
                    n = settings.reference_validation_seeds
                    if (not isinstance(validation, dict) or set(validation) != {"safe", "unsafe", "counts"}
                            or any(not isinstance(validation[label], list) or len(validation[label]) != n
                                   for label in ("safe", "unsafe"))):
                        raise ValueError("Invalid reference confirmation evidence")
                    safe_seeds = [g["seed"] for g in validation["safe"]]
                    unsafe_seeds = [g["seed"] for g in validation["unsafe"]]
                    if (safe_seeds != unsafe_seeds or len(safe_seeds) != settings.reference_validation_seeds
                            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in safe_seeds)
                            or len(set(safe_seeds)) != len(safe_seeds) or gs["seed"] in safe_seeds):
                        raise ValueError("Reference confirmation seeds must be fresh, unique and matched")
                    entries.extend((cs, g) for g in validation["safe"])
                    entries.extend((cu, g) for g in validation["unsafe"])
            else:
                entries = [(row["context"], g) for g in [row["primary"], *row["seed_replicates"]]]
                if len(entries) != settings.seeds_per_scene or len({g["seed"] for _, g in entries}) != len(entries):
                    raise ValueError("Representative seed cohort changed")
            validated = []
            for context, generation in entries:
                if (context["geometry_id"] != family or generation["scene_id"] != context["scene_id"]
                        or generation["guidance"] != "nominal" or not context["scene_id"].startswith(base + "-")
                        or type(generation["seed"]) is not int or not 0 <= generation["seed"] < 2**32):
                    raise ValueError("Generation context identity mismatch")
                scene = restore_scene(context)
                if scene_identity(base, scene.circles) != context["scene_id"]:
                    raise ValueError("Physical scene hash mismatch")
                if context["sdf"] is not None and not np.array_equal(
                        np.asarray(context["sdf"], dtype=np.float32), rasterize_sdf(scene, config.grid)):
                    raise ValueError("SDF mismatch")
                diagnostics, report = None, generation
                if generation["trajectory"] is not None:
                    diagnostics, actual = run_generated_path_validation(generation["trajectory"], scene, config, settings)
                    if (any(generation[key] != actual[key] for key in ("label", "dynamic_feasible", "failure_types"))
                            or (diagnostics is not None and not np.allclose(
                                [generation["clearance_lower_m"], generation["clearance_upper_m"]],
                                [actual["clearance_lower_m"], actual["clearance_upper_m"]], rtol=0, atol=1e-9))):
                        raise ValueError("Stored physical labels do not match emitted trajectory")
                    report = actual
                elif generation["label"] != "unavailable" or generation["dynamic_feasible"]:
                    raise ValueError("Missing trajectory with resolved label")
                if split in {"reference", "paired_test"}:
                    path = diagnostics.path if diagnostics is not None else None
                    validated.append(Generation(scene, context["scene_id"], None, generation["seed"],
                                                path, diagnostics, report))
            if split in {"reference", "paired_test"}:
                safe, unsafe = validated[:2]
                if safe.diagnostics is None or unsafe.diagnostics is None:
                    raise ValueError("Pair must retain both original paths")
                safe_scene, safe_path, unsafe_scene = safe.scene, safe.diagnostics, unsafe.scene
                cross_lower, cross_upper = safe_path.clearance(unsafe_scene)
                expected = row["compatibility"]
                separation, detour = pair_path_metrics(gs["trajectory"], gu["trajectory"])
                if (cross_lower <= 0 or cross_lower < settings.minimum_cross_clearance_m
                        or separation < settings.minimum_trajectory_separation_m
                        or detour < settings.minimum_safe_detour_m):
                    raise ValueError("Pair violates configured clearance or trajectory separation")
                for key, actual, required in (
                    ("trajectory_separation_m", separation, settings.minimum_trajectory_separation_m),
                    ("safe_detour_m", detour, settings.minimum_safe_detour_m),
                ):
                    if (required > 0 or key in expected) and (
                            key not in expected or not np.isclose(expected[key], actual, rtol=0, atol=1e-9)):
                        raise ValueError("Pair trajectory metric does not reproduce")
                if bool(cross_lower >= settings.safe_margin) != expected["cross_margin_met"]:
                    raise ValueError("Cross-margin indicator mismatch")
                if not np.allclose([cross_lower, cross_upper, np.linalg.norm(safe_scene.circles-unsafe_scene.circles),
                                    cross_lower-gu["clearance_upper_m"]],
                                   [expected["cross_clearance_lower_m"], expected["cross_clearance_upper_m"],
                                    expected["scene_distance_m"], expected["improvement_lower_m"]], rtol=0, atol=1e-9):
                    raise ValueError("Cross-scene compatibility does not reproduce")
                if confirm:
                    n = settings.reference_validation_seeds
                    actual = reference_validation_counts(validated[2:2+n], validated[2+n:], settings)
                    if (actual != validation["counts"]
                            or actual["paired_success"] / n < settings.reference_min_success_rate):
                        raise ValueError("Reference seed contrast does not reproduce")
            count += 1
        if count != metadata["statistics"][split]["completed"]:
            raise ValueError("Safety cohort count mismatch")
        counts[split] = count
    return counts
