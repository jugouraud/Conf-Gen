"""Generate and publish a versioned, nominal-only local-SDF dataset."""

import json
import os
import platform
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

import numpy as np
import scipy

from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.trajectory_flow.generate_local_scenes import (
    forbidden_distance,
    rasterize_sdf,
    run_local_scene_generation,
)
from backend.src.trajectory_flow.local_dataset_config import SPLITS, LocalDatasetConfig
from backend.src.trajectory_flow.sample_local_references import (
    run_local_reference_sampling,
)

SCHEMA = "local-sdf-nominal-v1"


def _mirror(scene, rows):
    reflected = replace(scene, polygon=scene.polygon * [1, -1],
                        circles=scene.circles * [1, -1, 1], goal=scene.goal * [1, -1],
                        preferred_side=-scene.preferred_side)
    result = [dict(row, states=row["states"] * [1, -1, -1, 1, -1],
                   coefficients=row["coefficients"] * np.array([[1], [-1]]),
                   amplitude_m=-row["amplitude_m"], deviation_side=-row["deviation_side"])
              for row in rows]
    return reflected, result


def _save_scene(root, scene_id, split, scene, rows, grid):
    sdf = rasterize_sdf(scene, grid)
    file = root / "scenes" / f"{scene_id}.npz"
    states = np.stack([row["states"] for row in rows])
    np.savez(file, sdf=sdf, goal=scene.goal, speed=np.asarray(scene.speed),
             origin=np.asarray(scene.frame.origin), heading=np.asarray(scene.frame.heading),
             polygon=scene.polygon, circles=scene.circles, states=states,
             coefficients=np.stack([row["coefficients"] for row in rows]),
             deviation_side=np.asarray([row["deviation_side"] for row in rows], dtype=np.int8),
             clearance=np.asarray([row["clearance_lower_m"] for row in rows]))
    return {"scene_id": scene_id, "geometry_id": scene.geometry_id, "split": split,
            "scenario": scene.scenario, "references": len(rows),
            "file_sha256": calculate_file_sha256(file)}


def run_local_dataset_generation(config: LocalDatasetConfig, output: Path,
                                 progress: Callable[[dict], None] | None = None) -> dict:
    """Fixed quota per split/scenario; all variants of a geometry stay together.

    Fresh directory publication only; an exhausted budget fails rather than
    silently publishing a biased or incomplete training population.
    """
    output = Path(output)
    if output.exists():
        raise ValueError("Dataset output must not already exist")
    output.parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    (root / "scenes").mkdir()
    cfg, grid, vehicle = config.dataset, config.grid, config.vehicle
    groups = [(split, scenario, i) for split in SPLITS for scenario in cfg.scenarios
              for i in range(cfg.groups(split))]
    seeds = np.random.SeedSequence(cfg.seed).spawn(len(groups))
    used, records = set(), []
    reasons, rejected_scenes = Counter(), Counter()
    accepted_candidates, discarded_candidates = 0, 0
    stats = {split: {s: {"groups": 0, "scenes": 0, "targets": 0, "left": 0, "right": 0, "direct": 0,
                         "both_sides_scenes": 0, "obstacle_counts": Counter()}
                     for s in cfg.scenarios} for split in SPLITS}
    clearance_values = {split: [] for split in SPLITS}
    try:
        for group_number, ((split, scenario, index), seed) in enumerate(zip(groups, seeds, strict=True), 1):
            rng = np.random.default_rng(seed)
            for _ in range(cfg.scene_attempts):
                scene = run_local_scene_generation(rng, scenario, cfg, (-1, 1)[index % 2])
                if scene.geometry_id in used:
                    rejected_scenes["repeated_geometry"] += 1
                    continue
                ends = np.stack((np.zeros(2), scene.goal))
                if np.min(forbidden_distance(ends, scene)) < vehicle.footprint_radius + cfg.clearance:
                    rejected_scenes["endpoint_clearance"] += 1
                    continue
                if not (grid.x_min <= scene.goal[0] <= grid.x_max and grid.y_min <= scene.goal[1] <= grid.y_max):
                    rejected_scenes["goal_outside_grid"] += 1
                    continue
                rows, rejected = run_local_reference_sampling(scene, rng, cfg, vehicle, grid=grid)
                accepted_candidates += len(rows)
                reasons.update(rejected)
                if len(rows) != cfg.references_per_scene:
                    discarded_candidates += len(rows)
                    rejected_scenes["insufficient_distinct_references"] += 1
                    continue
                break
            else:
                raise RuntimeError(f"Scene attempt budget exhausted: {split}/{scenario}/{index}; {dict(rejected_scenes)}; {dict(reasons)}")
            used.add(scene.geometry_id)
            cell = stats[split][scenario]
            cell["groups"] += 1
            for variant, (variant_scene, variant_rows) in enumerate(((scene, rows), _mirror(scene, rows))):
                # Mirrored siblings share one geometry identity and split.
                scene_id = f"{split}-{scenario}-{index:06d}-{variant}"
                records.append(_save_scene(root, scene_id, split, variant_scene, variant_rows, grid))
                cell["scenes"] += 1
                cell["targets"] += len(variant_rows)
                cell["left"] += sum(row["deviation_side"] == 1 for row in variant_rows)
                cell["right"] += sum(row["deviation_side"] == -1 for row in variant_rows)
                cell["direct"] += sum(row["deviation_side"] == 0 for row in variant_rows)
                cell["both_sides_scenes"] += int({-1, 1} <= {row["deviation_side"] for row in variant_rows})
                cell["obstacle_counts"][str(len(variant_scene.circles))] += 1
                clearance_values[split].extend(row["clearance_lower_m"] for row in variant_rows)
            if progress is not None:
                progress({"stage": "group", "split": split, "scenario": scenario,
                          "completed": group_number, "total": len(groups),
                          "accepted_candidates": accepted_candidates,
                          "discarded_candidates": discarded_candidates})
        manifest = root / "scenes.jsonl"
        with manifest.open("w", encoding="utf-8", newline="\n") as stream:
            for row in records:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        source_dir = Path(__file__).parent
        sources = [source_dir / name for name in ("generate_local_scenes.py", "local_dataset_config.py",
                                                  "sample_local_references.py", "validate_local_reference.py",
                                                  "format_local_dataset.py")]
        sources.append(source_dir.parent / "expert/config.py")
        attempted = accepted_candidates + sum(reasons.values())
        metadata = {"schema": SCHEMA, "config": asdict(config), "manifest_sha256": calculate_file_sha256(manifest),
                    "source_sha256": {str(p.relative_to(source_dir.parent)): calculate_file_sha256(p) for p in sources},
                    "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
                    "scene_count": len(records), "geometry_count": len(used), "target_count": sum(r["references"] for r in records),
                    "scenario_balance": stats, "rejected_scenes": dict(rejected_scenes),
                    "candidate_rejections": dict(reasons), "candidate_attempts": attempted,
                    "candidate_rejection_rate": sum(reasons.values()) / max(attempted, 1),
                    "feasible_candidates_discarded_with_scene": discarded_candidates,
                    "scene_rejection_rate": sum(rejected_scenes.values()) / (len(groups) + sum(rejected_scenes.values())),
                    "clearance_lower_bound_m": {split: dict(zip(("min", "p05", "median", "p95", "max"),
                                                                np.quantile(values, [0,.05,.5,.95,1]).tolist(), strict=True))
                                                for split, values in clearance_values.items()},
                    "split_policy": "geometry family assigned before sampling; mirrored siblings stay together",
                    "reference_policy": ("direct clear and non-blocking scenes; mandatory preferred-side wide detour on detour scenes"
                                         if cfg.experiment_mode == "wide_detour" else
                                         "zero detour first; speed diversity; increasing signed detours only if no direct candidate passes"),
                    "target_semantics": "XY at fixed physical nodes; full bicycle state and continuous polynomial witness retained; no safety labels"}
        write_json(root / "metadata.json", metadata)
        if output.exists():
            raise ValueError("Output appeared during generation")
        os.rename(root, output)
        return metadata
    finally:
        if root.exists():
            shutil.rmtree(root)
