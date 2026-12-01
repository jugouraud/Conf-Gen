"""H1: build a geometry-stratified development bank; never calibrate on it."""

import argparse
import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.trajectory_flow.anchor_data import context_from_scene
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.experiments.trajectory_flow.geometric_scenes import run_geometric_scenes
from backend.experiments.trajectory_flow.geometric_selection import MaximinSelection
from backend.src.common.storage import calculate_file_sha256, calculate_source_fingerprints
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import publish_record
from backend.src.expert.track import TrackSpec
from backend.src.expert.validate import validate_initial_scene
from backend.src.trajectory_flow.geometric_support import geometry_features, geometry_scales
from backend.src.trajectory_flow.train import load_flow_checkpoint
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling, signature_nodes


CONFIG = Path(__file__).with_name("safe_training_200k.toml")


def load_model(config_path, checkpoint, sha256):
    config, settings = read_configuration(config_path)
    model = load_flow_checkpoint(checkpoint, expected_sha256=sha256, device="cpu")
    if (config.vehicle.kind != "velocity_disc" or config.vehicle.output != "xy"
            or model.architecture.track != asdict(TrackSpec(**settings["track"]))
            or model.architecture.horizon != config.planner.horizon
            or not np.isclose(model.architecture.dt, config.planner.dt, atol=1e-12, rtol=0)
            or {g.name for g in config.guidance} != {"nominal", "left", "right"}
            or any(dict(model.guidance[g.name]) != {"side": g.side, "speed_scale": g.speed_scale,
                    "obstacle_index": g.obstacle_index} for g in config.guidance)):
        raise ValueError("Configuration differs from frozen trajectory model")
    return config, settings, model


def source_fingerprints():
    # Include the frozen implementation dependencies, not just the new CLI.
    return calculate_source_fingerprints([
        "backend/experiments/expert_trajectories/scenes.py",
        "backend/experiments/trajectory_flow/geometric_scenes.py",
        "backend/experiments/trajectory_flow/geometric_bank.py",
        "backend/experiments/trajectory_flow/geometric_selection.py",
        "backend/experiments/trajectory_flow/anchor_data.py",
        "backend/experiments/trajectory_flow/bank_data.py",
        "backend/src/expert/validate.py", "backend/src/expert/track.py",
        "backend/src/trajectory_flow/geometric_support.py",
        "backend/src/trajectory_flow/trajectory_signatures.py",
        "backend/src/trajectory_flow/model.py", "backend/src/trajectory_flow/representation.py",
        "backend/src/trajectory_flow/sample.py",
    ])


def sample_record(model, config, item, seed, *, steps, solver, count):
    scene = Scene.from_record(item.observation)
    guidance = next(g for g in config.guidance if g.name == item.guidance)
    trace = run_signature_sampling(model, context_from_scene(scene, config), item.guidance,
                                   seed=seed, steps=steps, solver=solver, count=count)
    physical = label_generated_reference(scene, guidance, config, trace.sample.reference)
    return {"seed": seed, "signature": item.support.signature(
                trace.signature, model.target_scale.detach().cpu().numpy()).tolist(),
            "initial": trace.states[0].tolist(), "terminal": trace.states[-1].tolist(),
            "trajectory": trace.sample.reference.tolist(), **physical}



def _group(item):
    return f"{item.support.kind}:{item.guidance}"


def _coverage(distances):
    return {"n": len(distances), "median": float(np.median(distances)),
            "p95": float(np.quantile(distances, .95)), "max": float(np.max(distances))}


def run_geometric_bank(config_path: Path, checkpoint: Path, output: Path, *,
                       sha256: str, count: int = 10_000, seed: int = 20261220,
                       max_seeds: int = 32, steps: int = 32, solver: str = "heun",
                       signature_count: int = 9, threads: int = 4,
                       pool_count: int | None = None) -> dict:
    """Retained quotas, selected by maximin distance before any seed search."""
    pool_count = 10 * count if pool_count is None else pool_count
    if (not 100 <= count <= 10_000 or count % 10 or not count <= pool_count <= 100_000
            or not 0 <= seed < 2**32 - 10 or not 2 <= max_seeds <= 64
            or not 1 <= threads <= 32 or solver not in {"euler", "heun"}):
        raise ValueError("Invalid bank budget (count must be divisible by ten)")
    nodes = signature_nodes(steps, signature_count)
    output = output.resolve()
    if output.exists() or any(output == p.resolve() or output in p.resolve().parents
                              or p.resolve() in output.parents for p in (config_path, checkpoint)):
        raise ValueError("Bank output must be new and disjoint from inputs")
    quotas = {"absent:nominal": count // 5, "nonblocking:nominal": count // 5,
              "blocking:left": 3 * count // 10, "blocking:right": 3 * count // 10}
    torch.set_num_threads(threads)
    output.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=threads), tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "bank"
        staging.mkdir()
        config, settings, model = load_model(config_path, checkpoint, sha256)
        if seed <= config.dataset.seed <= seed + 9:
            raise ValueError("Development and audit seeds must not overlap training")
        outcomes, coverage, retained = Counter(), Counter(), Counter()
        fingerprints, buckets = set(), defaultdict(list)
        for item in tqdm(run_geometric_scenes(config, settings, model, count=pool_count, seed=seed),
                         total=pool_count, desc="Candidate geometry (no diffusion)"):
            if item.fingerprint in fingerprints:
                raise ValueError("Duplicate development geometry")
            fingerprints.add(item.fingerprint)
            kind = item.support.kind
            cell = ":".join(map(str, item.cell))
            coverage[cell] += 1
            outcomes[f"sampled_{kind}"] += 1
            if validate_initial_scene(Scene.from_record(item.observation), config):
                outcomes[f"invalid_{kind}"] += 1
                continue
            # A static obstacle is exactly represented by its first/last prediction.
            # Compact the pool, rather than keeping 97 identical centres per scene.
            for obstacle in item.observation["obstacles"]:
                obstacle["times"] = [obstacle["times"][0], obstacle["times"][-1]]
                obstacle["centers"] = [obstacle["centers"][0], obstacle["centers"][-1]]
            buckets[_group(item)].append(item)
        scales_by_group, groups, pool_coverage, retained_by_group = {}, {}, {}, {}
        with (staging / "bank.jsonl").open("w", encoding="utf-8") as stream:
            for group_index, (key, quota) in enumerate(quotas.items()):
                candidates = buckets.pop(key, [])
                retained_by_group[key] = 0
                if not candidates:
                    continue
                kind = key.split(":")[0]
                vectors = np.stack([item.support.vectors for item in candidates])
                scales = geometry_scales(vectors, kind)
                scales_by_group[key] = scales.tolist()
                selection = MaximinSelection(geometry_features(vectors, kind, scales))
                # Each failed candidate is replaced by another farthest uncovered
                # candidate, up to twice the group quota (or pool exhaustion).
                with tqdm(total=quota, desc=f"Retained {key}") as progress:
                    for _ in range(2 * quota):
                        index = selection.next_index()
                        if index is None:
                            break
                        item = candidates[index]
                        outcomes[f"attempted_{key}"] += 1
                        members = {}
                        attempts = max_seeds if kind == "blocking" else 1
                        for attempt in range(attempts):
                            draw = int(np.random.SeedSequence(seed, spawn_key=(100, group_index, index, attempt)).generate_state(1)[0])
                            if any(member["seed"] == draw for member in members.values()):
                                continue
                            sample = sample_record(model, config, item, draw, steps=steps,
                                                   solver=solver, count=signature_count)
                            members.setdefault(sample["label"], sample)
                            if "safe" in members and (kind != "blocking" or "unsafe" in members):
                                break
                        if "safe" not in members or (kind == "blocking" and "unsafe" not in members):
                            outcomes[f"unretained_{kind}"] += 1
                            continue
                        if kind != "blocking":
                            members.pop("unsafe", None)
                        row = {"observation": item.observation, "guidance": item.guidance,
                               "fingerprint": item.fingerprint, "kind": kind, "cell": item.cell,
                               "support": item.support.vectors.tolist(), "members": members}
                        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                        selection.retain(index)
                        outcomes[f"retained_{kind}"] += 1
                        outcomes[f"retained_{kind}_{item.guidance}"] += 1
                        retained[":".join(map(str, item.cell))] += 1
                        retained_by_group[key] += 1
                        progress.update(1)
                        if retained_by_group[key] == quota:
                            break
                if selection.retained:
                    groups[key] = selection.features[selection.retained]
                    pool_coverage[key] = _coverage(np.sqrt(selection.nearest))
        # Independent geometry-only development audit, never used for fitting,
        # selection or replacement. Calibration/test remain separate one-seed draws.
        audit_seed, audit_count = seed + 5, 1000
        audit = defaultdict(list)
        for item in run_geometric_scenes(config, settings, model, count=audit_count, seed=audit_seed):
            if item.fingerprint in fingerprints:
                raise ValueError("Coverage audit overlaps development pool")
            fingerprints.add(item.fingerprint)
            key = _group(item)
            if key not in groups or validate_initial_scene(Scene.from_record(item.observation), config):
                continue
            feature = geometry_features(item.support.vectors, item.support.kind, scales_by_group[key])
            audit[key].append(float(cdist(feature[None], groups[key]).min()))
        model.assert_frozen()
        publish_record(staging / "fingerprints.json", sorted(fingerprints))
        complete = retained_by_group == quotas
        report = {"schema": "trajectory-geometric-bank-v2", "status": "complete" if complete else "insufficient_bank",
                  "role": "development", "checkpoint_sha256": sha256, "revision": model.revision,
                  "config_sha256": calculate_file_sha256(config_path), "implementation": source_fingerprints(),
                  "seed": seed, "count": count, "pool_count": pool_count, "max_seeds": max_seeds,
                  "steps": steps, "solver": solver, "signature_count": signature_count,
                  "signature_nodes": list(nodes), "threads": threads,
                  "numpy_version": np.__version__, "torch_version": str(torch.__version__),
                  "geometry_scales": scales_by_group, "geometry_weights": [.7, .3],
                  "quotas": quotas, "retained_by_group": retained_by_group,
                  "shortfall_by_group": {key: quota - retained_by_group[key] for key, quota in quotas.items()},
                  "pool_coverage": pool_coverage, "coverage_seed": audit_seed, "coverage_count": audit_count,
                  "independent_geometry_coverage": {key: _coverage(audit[key]) if audit[key] else {"n": 0}
                                                    for key in quotas},
                  "outcomes": dict(outcomes), "sampled_cells": dict(coverage), "retained_cells": dict(retained),
                  "missing_cells": sorted(set(coverage) - set(retained)),
                  "bank_sha256": calculate_file_sha256(staging / "bank.jsonl"),
                  "fingerprints_sha256": calculate_file_sha256(staging / "fingerprints.json")}
        publish_record(staging / "summary.json", report)
        os.replace(staging, output)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--pool-count", type=int, help="Geometry-only pool (default: 10 * count)")
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--max-seeds", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = run_geometric_bank(args.config, args.checkpoint, args.output, sha256=args.sha256,
        count=args.count, seed=args.seed, max_seeds=args.max_seeds, threads=args.threads, pool_count=args.pool_count)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
