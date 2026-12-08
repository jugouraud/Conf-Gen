"""Audit expert reconstruction before changing latent resolution; never use test data."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.trajectory_flow.generate_local_scenes import EgoFrame, LocalScene
from backend.src.trajectory_flow.local_sdf_model import (
    LocalSDFRepresentation,
    make_local_context,
)
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    read_local_scene,
    read_scene_manifest,
)


def run_representation_audit(dataset: Path, knots: list[int], scenes_per_scenario: int) -> dict:
    metadata, config = read_local_metadata(dataset)
    horizon, dt = config.dataset.horizon, config.dataset.dt
    if (not knots or len(set(knots)) != len(knots) or
            any(type(k) is not int or not 1 <= k < horizon for k in knots) or
            type(scenes_per_scenario) is not int or not 1 <= scenes_per_scenario <= 10000):
        raise ValueError("Use distinct knot counts in [1,H-1] and a bounded scene budget")
    manifest = read_scene_manifest(dataset, config)
    codecs = {k: LocalSDFRepresentation(horizon, k) for k in knots}
    safety = SafetySettings()
    records = []
    for split in ("train", "validation"):
        for scenario in config.dataset.scenarios:
            rows = [r for r in manifest if r["split"] == split and r["scenario"] == scenario]
            for row in rows[:scenes_per_scenario]:
                arrays = read_local_scene(dataset, row, config)
                scene = LocalScene(EgoFrame(tuple(arrays["origin"]), float(arrays["heading"])),
                                   arrays["polygon"], arrays["circles"], arrays["goal"],
                                   float(arrays["speed"]), scenario, row["geometry_id"], 0)
                context = make_local_context(row["scene_id"], scene.goal, scene.speed,
                                             arrays["sdf"], config.grid, horizon, dt)
                targets = arrays["states"][..., :2]
                original = [run_generated_path_validation(p, scene, config, safety)[1] for p in targets]
                for k, codec in codecs.items():
                    projected = codec.decode(codec.encode(targets, [context] * len(targets)))
                    for index, (target, path, before) in enumerate(zip(targets, projected, original, strict=True)):
                        _, after = run_generated_path_validation(path, scene, config, safety)
                        records.append({"split": split, "scenario": scenario, "scene_id": row["scene_id"],
                                        "geometry_id": row["geometry_id"], "reference": index, "knots": k,
                                        "xy_rms_m": float(np.sqrt(np.mean((path - target)**2))),
                                        "max_position_error_m": float(np.linalg.norm(path - target, axis=1).max()),
                                        "original": before, "projected": after})
    summaries = {}
    for k in knots:
        summaries[str(k)] = {}
        for split in ("train", "validation"):
            rows = [r for r in records if r["knots"] == k and r["split"] == split]
            summaries[str(k)][split] = {
                "references": len(rows), "geometry_families": len({r["geometry_id"] for r in rows}),
                "scenario_counts": dict(Counter(r["scenario"] for r in rows)),
                "original_labels": dict(Counter(r["original"]["label"] for r in rows)),
                "projected_labels": dict(Counter(r["projected"]["label"] for r in rows)),
                "original_dynamic_feasible": sum(r["original"]["dynamic_feasible"] for r in rows),
                "projected_dynamic_feasible": sum(r["projected"]["dynamic_feasible"] for r in rows),
                "lost_dynamic_feasibility": sum(r["original"]["dynamic_feasible"] and not
                                                r["projected"]["dynamic_feasible"] for r in rows),
                "lost_clearance_safety": sum(r["original"]["label"] == "safe" and
                                             r["projected"]["label"] != "safe" for r in rows),
                "projected_failures": dict(Counter(reason for r in rows for reason in r["projected"]["failure_types"])),
                "xy_rms_p50_p95_max_m": np.quantile([r["xy_rms_m"] for r in rows], [.5, .95, 1]).tolist(),
                "max_position_error_m": max(r["max_position_error_m"] for r in rows),
            }
    return {"schema": "local-sdf-reconstruction-audit-v1", "dataset_id": metadata["manifest_sha256"],
            "dataset_metadata_sha256": calculate_file_sha256(dataset / "metadata.json"),
            "horizon": horizon, "dt": dt, "scenes_per_scenario": scenes_per_scenario,
            "knots": knots, "summary": summaries, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--knots", type=int, nargs="+", required=True)
    parser.add_argument("--scenes-per-scenario", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if args.output.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("Audit output must be separate from the immutable dataset")
    write_json(args.output, run_representation_audit(args.dataset, args.knots, args.scenes_per_scenario))


if __name__ == "__main__":
    main()
