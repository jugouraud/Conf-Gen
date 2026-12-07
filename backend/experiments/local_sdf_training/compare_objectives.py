"""Compare original sampled paths on held-out validation scenes and fixed seeds."""

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial import polynomial as poly
from scipy.interpolate import CubicSpline

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.sample_safety_pairs import run_pair_search
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.trajectory_flow.generate_local_scenes import (
    SCENARIOS,
    EgoFrame,
    LocalScene,
)
from backend.src.trajectory_flow.local_sdf_model import make_local_context
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    read_local_scene,
    read_scene_manifest,
)
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint


def _bounds(coef):
    # Independently reproduce the validator's conservative Bernstein hull for
    # per-channel reporting; the authoritative feasibility decision stays there.
    degree = len(coef) - 1
    bernstein = [sum(coef[k] * comb(j, k) / comb(degree, k) for k in range(j + 1))
                 for j in range(degree + 1)]
    guard = 1e-10 * (1 + np.abs(coef).sum())
    return min(bernstein) - guard, max(bernstein) + guard


def _absolute_bound(coef):
    return max(map(abs, _bounds(coef)))


def _dot(a, b):
    return poly.polyadd(poly.polymul(a[0], b[0]), poly.polymul(a[1], b[1]))


def _cross(a, b):
    return poly.polysub(poly.polymul(a[0], b[1]), poly.polymul(a[1], b[0]))

def derivative_metrics(path, config):
    """Separate limit flags using the unchanged validator's conservative algebra.

    Dense physical peaks are reported separately; undefined curvature at rest
    counts as a violation, never as a zero or a dropped sample.
    """
    data, vehicle = config.dataset, config.vehicle
    times = np.arange(data.horizon + 1) * data.dt
    curve = CubicSpline(times, path, axis=0)
    limits = [min(vehicle.max_speed, vehicle.state_upper[3]),
              min(vehicle.max_acceleration, -vehicle.input_lower[0], vehicle.input_upper[0]),
              min(vehicle.max_steering, -vehicle.state_lower[4], vehicle.state_upper[4]),
              min(vehicle.max_steering_rate, -vehicle.input_lower[1], vehicle.input_upper[1])]
    flags = np.zeros(4, dtype=bool)
    for i in range(data.horizon):
        p = curve.c[::-1, i, :].T * data.dt ** np.arange(4)
        v = [poly.polyder(c) / data.dt for c in p]
        a = [poly.polyder(c) / data.dt for c in v]
        j = [poly.polyder(c) / data.dt for c in a]
        lo, hi = _bounds(_dot(v, v))
        flags[0] |= hi > limits[0]**2 or lo <= max(data.minimum_speed, vehicle.state_lower[3])**2 or _bounds(v[0])[0] <= 0
        flags[1] |= _bounds(_dot(a, a))[1] > limits[1]**2
        if lo <= 0:
            flags[2:] = True  # No finite conservative curvature bound.
        else:
            cross = _cross(v, a)
            numerator = poly.polysub(poly.polymul(_cross(v, j), _dot(v, v)),
                                     3 * poly.polymul(cross, _dot(v, a)))
            flags[2] |= np.arctan(vehicle.wheelbase * _absolute_bound(cross) / lo**1.5) > limits[2]
            flags[3] |= vehicle.wheelbase * _absolute_bound(numerator) / lo**2.5 > limits[3]
    dense = np.linspace(0, times[-1], data.horizon * 16 + 1)
    v, a, j = (curve(dense, order) for order in (1, 2, 3))
    speed = np.linalg.norm(v, axis=-1)
    dot = (v * a).sum(-1)
    cross = v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]
    if np.any(speed <= 1e-9):
        peaks = [float(speed.max()), None, None, None]
    else:
        curvature = cross / speed**3
        curvature_rate = ((v[:, 0] * j[:, 1] - v[:, 1] * j[:, 0]) * speed**2 - 3 * cross * dot) / speed**5
        peaks = [float(speed.max()), float(np.max(np.abs(dot / speed))),
                 float(np.max(np.abs(np.arctan(vehicle.wheelbase * curvature)))),
                 float(np.max(np.abs(vehicle.wheelbase * curvature_rate / (1 + (vehicle.wheelbase * curvature)**2))))]
    return dict(zip(("speed", "acceleration", "steering", "steering_rate"), flags.tolist(), strict=True)), peaks


def evaluate(model, root, config, rows, seeds, safety):
    reports, peaks, violations, diversities, pair_counts = [], [], Counter(), [], Counter()

    def sample(scene_id, scene, sdf, seed):
        context = make_local_context(scene_id, scene.goal, scene.speed, sdf, config.grid,
                                     config.dataset.horizon, config.dataset.dt)
        return run_flow_sampling(model, context, "nominal", seed=seed,
                                 steps=safety.steps, solver=safety.solver).reference

    for row in rows:
        arrays = read_local_scene(root, row, config)
        scene = LocalScene(EgoFrame(tuple(arrays["origin"]), float(arrays["heading"])),
                           arrays["polygon"], arrays["circles"], arrays["goal"], float(arrays["speed"]),
                           row["scenario"], row["geometry_id"], 0)
        paths = []
        for seed in seeds:
            path = sample(row["scene_id"], scene, arrays["sdf"], seed)
            _, report = run_generated_path_validation(path, scene, config, safety)
            flags, peak = derivative_metrics(path, config)
            violations.update({key: int(value) for key, value in flags.items()})
            reports.append({"scene": row["scene_id"], "seed": seed, **report, "violations": flags, "peaks": peak})
            peaks.append(peak)
            paths.append(path)
        diversities.extend(float(np.sqrt(np.mean((a - b)**2))) for i, a in enumerate(paths) for b in paths[i+1:])
        if len(scene.circles):
            for seed in seeds:
                pair, counts = run_pair_search(scene, row["scene_id"], seed, np.random.default_rng(seed),
                                               config, safety, sample)
                pair_counts.update(searches=1, pairs=int(pair is not None), generations=counts["generations"])
        print(f"Evaluated {row['scene_id']}", flush=True)
    count = len(reports)
    distributions = {}
    for index, name in enumerate(("speed_mps", "tangential_acceleration_mps2", "steering_rad", "steering_rate_radps")):
        values = [p[index] for p in peaks if p[index] is not None]
        distributions[name] = {"undefined": count - len(values), "quantiles_p50_p90_p95_p99_max":
                               np.quantile(values, [.5, .9, .95, .99, 1]).tolist() if values else None}
    return {"samples": count, "dynamic_feasibility_rate": sum(r["dynamic_feasible"] for r in reports) / count,
            "violation_rates": {key: value / count for key, value in violations.items()},
            "peak_distributions": distributions,
            "collision_rate": sum(r["label"] == "unsafe" for r in reports) / count,
            "indeterminate_rate": sum(r["label"] == "indeterminate" for r in reports) / count,
            "diversity_mean_pairwise_xy_rms_m": float(np.mean(diversities)),
            "pair_generation": dict(pair_counts, yield_per_search=pair_counts["pairs"] / max(1, pair_counts["searches"])),
            "records": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes-per-scenario", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--compare-knots", action="store_true",
                        help="Compare two FM-only models differing only in knot count")
    args = parser.parse_args()
    if args.scenes_per_scenario < 1 or len(set(args.seeds)) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive scene count and at least two distinct seeds")
    if args.output.exists():
        parser.error("Output already exists")
    torch.set_num_threads(2)
    metadata, config = read_local_metadata(args.dataset)
    manifest = read_scene_manifest(args.dataset, config)
    rows = [r for scenario in SCENARIOS for r in
            [r for r in manifest if r["split"] == "validation" and r["scenario"] == scenario][:args.scenes_per_scenario]]
    checkpoints = [json.loads((directory / "metadata.json").read_text()) for directory in (args.baseline, args.combined)]
    baseline, combined = checkpoints
    if args.compare_knots:
        a, b = baseline["architecture"], combined["architecture"]
        if (a["knots"] == b["knots"] or
                {k: v for k, v in a.items() if k != "knots"} != {k: v for k, v in b.items() if k != "knots"}):
            raise ValueError("Knot ablation requires different knots and identical other architecture fields")
    elif baseline["architecture"] != combined["architecture"]:
        raise ValueError("Unmatched models: architecture")
    for key in ("dataset_id", "expert_manifest_sha256", "fit_groups", "validation_groups", "epochs_run"):
        if baseline[key] != combined[key]:
            raise ValueError(f"Unmatched models: {key}")
    if (baseline["dataset_id"] != metadata["manifest_sha256"]
            or baseline["expert_manifest_sha256"] != calculate_file_sha256(args.dataset / "metadata.json")):
        raise ValueError("Evaluation dataset differs from training dataset")
    def strip(settings):
        return {k: v for k, v in settings.items() if not k.startswith("dynamic_")}
    baseline_weight = baseline["settings"].get("dynamic_weight", 0)
    combined_weight = combined["settings"].get("dynamic_weight", 0)
    if (strip(baseline["settings"]) != strip(combined["settings"]) or baseline_weight != 0
            or (combined_weight != 0 if args.compare_knots else combined_weight <= 0)):
        raise ValueError("Expected matched training settings for the selected ablation")
    safety = SafetySettings(steps=args.steps)
    result = {"split": "validation", "seeds": args.seeds, "scene_ids": [r["scene_id"] for r in rows],
              "checkpoint_digests": [m["weights_sha256"] for m in checkpoints],
              "steps": args.steps, "solver": safety.solver,
              "comparison": "knots" if args.compare_knots else "objective",
              "architectures": [m["architecture"] for m in checkpoints],
              "dynamic_settings": [{k: v for k, v in m["settings"].items() if k.startswith("dynamic_")}
                                   for m in checkpoints]}
    for name, directory, meta in zip(("baseline", "combined"), (args.baseline, args.combined), checkpoints, strict=True):
        model = load_flow_checkpoint(directory, expected_sha256=meta["weights_sha256"])
        result[name] = evaluate(model, args.dataset, config, rows, args.seeds, safety)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
