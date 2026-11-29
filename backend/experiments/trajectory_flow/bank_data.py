"""Sample a frozen flow on independent scenarios for matched bank preparation."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.experiments.trajectory_flow.build_safe_signature_bank import (
    evaluate_signature_bank,
)
from backend.experiments.trajectory_flow.seed_robustness import _select_targets
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Example
from backend.src.control.model import TorchTrajectoryAdapter
from backend.src.control.probes import run_probe_construction
from backend.src.control.signatures import signature_distances
from backend.src.expert.config import ExpertConfig, Guidance
from backend.src.expert.pipeline import run_expert_pipeline
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import (
    digest,
    publish_jsonl,
    publish_record,
    read_record,
)
from backend.src.expert.track import TrackSpec, track_for
from backend.src.expert.validate import run_expert_validation
from backend.src.trajectory_flow.data import context_from_target
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint


def label_generated_reference(
    scene: Scene, guidance: Guidance, config: ExpertConfig, path: np.ndarray,
) -> dict:
    """Use the existing physical validator for a generated disc trajectory."""
    path = np.asarray(path, dtype=np.float64)
    if path.shape != (config.planner.horizon + 1, 2) or not np.isfinite(path).all():
        raise ValueError("Generated reference has invalid shape or values")
    controls = np.diff(path, axis=0) / config.planner.dt
    times = scene.start_time + np.arange(len(path)) * config.planner.dt
    validation = run_expert_validation(
        scene, guidance, config, path, controls, times, path
    )
    obstacle_clearance = validation.get("minimum_clearance")
    track_clearance = float(np.min(track_for(scene.track).boundary_clearance(
        path, config.vehicle.footprint_radius
    )))
    residual = validation.get("maximum_constraint_residual")
    margins = [track_clearance]
    if obstacle_clearance is not None:
        margins.append(obstacle_clearance - config.planner.required_clearance)
    if not validation["valid"]:
        margins.append(-max(float(residual or 0.0), config.planner.validation_tolerance))
    return {
        "label": "safe" if validation["valid"] else "unsafe",
        "safety_score": float(min(margins)),
        "minimum_obstacle_clearance_m": obstacle_clearance,
        "minimum_track_clearance_m": track_clearance,
        "validation": validation,
    }


def select_matched_pairs(
    samples: list[dict], limit: int, sampling_policy: str = "nominal",
) -> list[dict]:
    """Pair opposite outcomes only within one context, guidance and policy."""
    if sampling_policy not in {"nominal", "stress"}:
        raise ValueError("Unknown sampling policy for matched pairs")
    grouped = defaultdict(lambda: {"safe": [], "unsafe": []})
    for row in samples:
        if row["sampling_policy"] == sampling_policy and row.get("label") in {"safe", "unsafe"}:
            grouped[row["context_id"]][row["label"]].append(row["sample_id"])
    pairs = []
    for context_id in sorted(grouped, key=lambda item: (digest(item), item)):
        labels = grouped[context_id]
        if labels["safe"] and labels["unsafe"]:
            pairs.append({
                "context_id": context_id,
                "safe_sample_id": min(labels["safe"]),
                "unsafe_sample_id": min(labels["unsafe"]),
            })
        if len(pairs) == limit:
            break
    return pairs


def retrieve_contextual_pairs(
    query_signature: np.ndarray, contexts: list[dict], pairs: list[dict], k: int,
) -> list[dict]:
    """Retrieve matched labels by original fixed-probe context distance."""
    if type(k) is not int or not 1 <= k <= len(pairs):
        raise ValueError("K must be within the matched-pair bank")
    by_id = {row["context_id"]: row for row in contexts}
    references = np.stack([
        np.asarray(by_id[pair["context_id"]]["probe_signature"], dtype=np.float64)
        for pair in pairs
    ])
    query = np.asarray(query_signature, dtype=np.float64)
    if not np.isfinite(query).all() or not np.isfinite(references).all():
        raise ValueError("Context retrieval requires finite probe signatures")
    distances = signature_distances(query, references)
    return [pair for _, _, pair in sorted(
        (float(distance), pair["context_id"], pair)
        for distance, pair in zip(distances, pairs, strict=True)
    )[:k]]


def run_bank_data(
    scenario_config: Path, scenarios_output: Path, checkpoint: Path,
    trusted_sha256: str, output: Path, *, scenario_seed: int,
    scenario_count: int, scene_count: int, seeds: tuple[int, ...],
    probe_count: int, bank_size: int, steps: int, solver: str,
    stress_steps: int | None = None,
) -> dict:
    if type(scenario_seed) is not int or not 0 <= scenario_seed < 2**32:
        raise ValueError("Scenario seed must be uint32")
    if type(scenario_count) is not int or not 16 <= scenario_count <= 200_000:
        raise ValueError("Scenario count must be in 16..200000")
    if type(scene_count) is not int or not 3 <= scene_count <= min(4096, scenario_count // 2):
        raise ValueError("Bank scene count exceeds the independent scenario pool")
    if (not seeds or len(seeds) > 256 or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)):
        raise ValueError("Use 1..256 distinct uint32 sampler seeds")
    if type(probe_count) is not int or not 1 <= probe_count <= 256:
        raise ValueError("Probe count must be in 1..256")
    if type(bank_size) is not int or not 1 <= bank_size <= scene_count:
        raise ValueError("Bank size must be in 1..scene_count")
    if type(steps) is not int or not 1 <= steps <= 256 or solver not in {"euler", "heun"}:
        raise ValueError("Invalid nominal sampling policy")
    if stress_steps is not None and (type(stress_steps) is not int or not 1 <= stress_steps < steps):
        raise ValueError("Stress steps must be positive and below nominal steps")
    if scene_count * len(seeds) * (2 if stress_steps is not None else 1) > 32_768:
        raise ValueError("Bank sample budget exceeds 32768 generated trajectories")
    if len({scenario_config.resolve(), scenarios_output.resolve(), checkpoint.resolve(), output.resolve()}) != 4:
        raise ValueError("Configuration, scenarios, checkpoint and bank paths must be distinct")
    if output.exists():
        raise ValueError("Bank output must be new")

    config, settings = read_configuration(scenario_config)
    if scenario_seed == config.dataset.seed:
        raise ValueError("Bank scenario seed must differ from the training scenario seed")
    if config.vehicle.kind != "velocity_disc" or config.vehicle.output != "xy":
        raise ValueError("Bank labeling requires velocity-disc XY trajectories")
    config = replace(config, dataset=replace(config.dataset, seed=scenario_seed))
    settings = dict(settings, count=scenario_count)
    checkpoint_meta = read_record(checkpoint / "metadata.json")
    model = load_flow_checkpoint(checkpoint, expected_sha256=trusted_sha256, device="cpu")
    if model.architecture.track != asdict(TrackSpec(**settings["track"])):
        raise ValueError("Bank circuit differs from frozen model")
    if model.architecture.horizon != config.planner.horizon or not np.isclose(
        model.architecture.dt, config.planner.dt, atol=1e-12, rtol=0
    ):
        raise ValueError("Bank horizon or timestep differs from frozen model")
    if any(g.name not in model.guidance or dict(model.guidance[g.name]) != {
        "side": g.side, "speed_scale": g.speed_scale,
        "obstacle_index": g.obstacle_index,
    } for g in config.guidance):
        raise ValueError("Bank guidance catalogue differs from frozen model")
    if scene_count * probe_count * model.codec.dimension > 16_000_000:
        raise ValueError("Bank signature matrix exceeds the configured size budget")
    raw_scenes, source = run_scene_sampling(settings, config)
    if scenarios_output.exists() and (scenarios_output / "frozen.json").exists():
        raise ValueError("Scenario output exists; use a fresh path for independent bank data")
    generated = run_expert_pipeline(config, raw_scenes, scenarios_output, scene_source=source)
    if generated["status"] != "complete":
        raise ValueError("Independent scenario generation has no usable contexts")
    manifest = read_record(scenarios_output / "frozen.json")
    trained_ids = {checkpoint_meta.get("dataset_id")}
    trained_ids.update(item.get("dataset_id") for item in checkpoint_meta.get("dataset_provenance", ()))
    if manifest["dataset_id"] in trained_ids:
        raise ValueError("Bank scenarios overlap the model training dataset")

    selected = _select_targets(
        scenarios_output / "splits" / "train.jsonl", scene_count, scenario_seed
    )
    reference = _select_targets(
        scenarios_output / "splits" / "reference.jsonl", probe_count, scenario_seed + 1
    )

    def example(row: dict) -> Example:
        name = row["guidance"]["name"]
        if name not in model.guidance or dict(model.guidance[name]) != {
            key: row["guidance"][key] for key in ("side", "speed_scale", "obstacle_index")
        }:
            raise ValueError("Scenario guidance differs from frozen model catalogue")
        context, _, track = context_from_target(
            row, model.architecture.horizon, model.architecture.dt, manifest["dataset_id"]
        )
        if track != model.architecture.track:
            raise ValueError("Bank circuit differs from frozen model")
        return Example(context, name, True)

    bank_examples = [example(row) for row in selected]
    groups = {
        "reference": [example(row) for row in reference],
        # Probe construction uses only reference; these distinct bank groups
        # satisfy its partition contract without reading calibration/test data.
        "detector_calibration": [bank_examples[0]],
        "output_calibration": [bank_examples[1]],
        "test": [bank_examples[2]],
    }
    adapter = TorchTrajectoryAdapter(model, model.revision, device="cpu")
    probes = run_probe_construction(adapter, groups, count=probe_count,
                                    steps=steps, seed=scenario_seed + 4)
    signatures = evaluate_signature_bank(model, probes, bank_examples, batch_size=64)
    context_rows, samples = [], []
    for row, example_row, signature in zip(selected, bank_examples, signatures, strict=True):
        context_id = row["scene_id"] + ":" + example_row.guidance
        context_rows.append({
            "context_id": context_id, "scene_id": row["scene_id"],
            "group_id": row["group_id"], "observation": row["observation"],
            "guidance": row["guidance"], "probe_signature": signature.tolist(),
            "signature_scope": "conditioning; seed-independent",
        })
        scene = Scene.from_record(row["observation"])
        guidance = Guidance(**row["guidance"])
        policies = [("nominal", steps)]
        if stress_steps is not None:
            policies.append(("stress", stress_steps))
        for policy, policy_steps in policies:
            for seed in seeds:
                sample_id = f"{context_id}:{policy}:{seed}"
                try:
                    generated_path = run_flow_sampling(
                        model, example_row.context, example_row.guidance,
                        seed=seed, steps=policy_steps,
                        solver=solver if policy == "nominal" else "euler",
                    ).reference
                    label = label_generated_reference(scene, guidance, config, generated_path)
                    with torch.inference_mode():
                        latent = model.normalize(
                            torch.as_tensor(generated_path[None], dtype=torch.float32),
                            [example_row.context],
                        )[0]
                        drift = model.drift(latent, 1.0, example_row.context, example_row.guidance)
                        effect = drift - model.baseline(latent, 1.0)
                    samples.append({
                        "sample_id": sample_id, "context_id": context_id,
                        "seed": seed, "sampling_policy": policy,
                        "generated_trajectory": generated_path.tolist(),
                        "trajectory_residual": latent[4:].detach().cpu().numpy().tolist(),
                        "trajectory_drift_effect": effect.detach().cpu().numpy().tolist(),
                        **label,
                    })
                except (ValueError, FloatingPointError, OverflowError) as exc:
                    samples.append({
                        "sample_id": sample_id, "context_id": context_id,
                        "seed": seed, "sampling_policy": policy,
                        "label": "sampling_failure", "error": str(exc)[:200],
                    })
    pairs = select_matched_pairs(samples, bank_size)
    stress_pairs = (
        select_matched_pairs(samples, bank_size, "stress") if stress_steps is not None else []
    )
    counts = Counter((row["sampling_policy"], row["label"]) for row in samples)
    context_counts = Counter(
        (row["context_id"], row["label"]) for row in samples
        if row["sampling_policy"] == "nominal" and row["label"] in {"safe", "unsafe"}
    )
    for context_row in context_rows:
        context_id = context_row["context_id"]
        observed = context_counts[context_id, "safe"] + context_counts[context_id, "unsafe"]
        context_row["nominal_failure_rate"] = (
            context_counts[context_id, "unsafe"] / observed if observed else None
        )
    output.mkdir(parents=True)
    np.savez_compressed(
        output / "probes.npz", states=probes.states, times=probes.times,
        episodes=np.asarray(probes.episodes, dtype="U"),
    )
    publish_jsonl(output / "contexts.jsonl", context_rows)
    publish_jsonl(output / "samples.jsonl", samples)
    publish_record(output / "bank.json", {
        "schema": "trajectory-flow-matched-bank-v1",
        "representation": "trajectory_drift_effect",
        "pairs": pairs,
        "stress_pairs": stress_pairs,
        "safe_sample_ids": [pair["safe_sample_id"] for pair in pairs],
        "unsafe_sample_ids": [pair["unsafe_sample_id"] for pair in pairs],
        "status": "complete" if len(pairs) >= bank_size else "insufficient_nominal_mixed_contexts",
        "stress_status": "available" if stress_pairs else "unavailable",
    })
    context_by_id = {row["context_id"]: row for row in context_rows}
    report = {
        "schema": "trajectory-flow-bank-data-v1",
        "scenario_dataset_id": manifest["dataset_id"],
        "checkpoint_sha256": trusted_sha256,
        "feature_source_sha256": calculate_file_sha256(Path(__file__)),
        "scenes": len(selected), "seeds_per_context": len(seeds),
        "scenario_generation": {
            "sampled": generated["metrics"]["scenes"],
            "validated_contexts": generated["metrics"]["validated_targets"],
            "trajectory_rejection_rate": 1 - generated["metrics"]["validated_targets"]
            / generated["metrics"]["scenes"],
        },
        "guidance_counts": dict(Counter(row["guidance"]["name"] for row in selected)),
        "obstacle_count_distribution": dict(Counter(
            str(len(row["observation"]["obstacles"])) for row in selected
        )),
        "sample_counts": {f"{policy}:{label}": count for (policy, label), count in counts.items()},
        "nominal_matched_pairs": len(pairs),
        "stress_matched_pairs": len(stress_pairs),
        "matched_guidance_counts": dict(Counter(
            context_by_id[pair["context_id"]]["guidance"]["name"]
            for pair in pairs
        )),
        "bank_size_requested": bank_size,
        "probe_count": len(probes.states),
        "probe_model_revision": probes.model_revision,
        "feature_scope": {
            "probe_signature": "conditioning-level, seed-independent",
            "trajectory_residual": "trajectory-level, seed-dependent",
            "trajectory_drift_effect": "trajectory-level, seed-dependent",
        },
        "artifacts": {name: calculate_file_sha256(output / name)
                      for name in ("probes.npz", "contexts.jsonl", "samples.jsonl", "bank.json")},
        "leace_physical_safety_guarantee": False,
    }
    publish_record(output / "summary.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario-config", type=Path, default=Path(__file__).with_name("safe_training_200k.toml"))
    parser.add_argument("--scenarios-output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario-seed", type=int, default=20261129)
    parser.add_argument("--scenario-count", type=int, default=4096)
    parser.add_argument("--scenes", type=int, default=1024)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--probes", type=int, default=32)
    parser.add_argument("--bank-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--solver", choices=("euler", "heun"), default="heun")
    parser.add_argument("--stress-steps", type=int)
    args = parser.parse_args(argv)
    print(json.dumps(run_bank_data(
        args.scenario_config, args.scenarios_output, args.checkpoint,
        args.sha256, args.output, scenario_seed=args.scenario_seed,
        scenario_count=args.scenario_count, scene_count=args.scenes,
        seeds=tuple(range(args.seeds)), probe_count=args.probes,
        bank_size=args.bank_size, steps=args.steps, solver=args.solver,
        stress_steps=args.stress_steps,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
