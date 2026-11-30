"""Generate a balanced, safe-only multi-time signature development bank.

The output is separate from matched pairs. Each accepted row contains one
physically validated obstacle-free nominal rollout and its seed-specific
signature; no unsafe member is synthesized.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.experiments.trajectory_flow.anchor_data import (
    context_from_scene,
    iter_records,
    physical_fingerprint,
)
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import (
    dataset_lock,
    publish_jsonl,
    publish_record,
    read_record,
)
from backend.src.expert.track import TrackSpec, track_for
from backend.src.expert.validate import validate_initial_scene
from backend.src.trajectory_flow.train import load_flow_checkpoint
from backend.src.trajectory_flow.trajectory_signatures import (
    run_signature_sampling,
    signature_nodes,
)


def _batch_path(output: Path, number: int) -> Path:
    return output / "batches" / f"batch-{number:05d}"


def _read_batch(
    path: Path, plan_sha: str, start: int, size: int, bins: int
) -> tuple[dict, Counter]:
    receipt = read_record(path / "summary.json")
    if (
        receipt.get("plan_sha256") != plan_sha
        or receipt.get("start_index") != start
        or receipt.get("candidate_count") != size
        or receipt.get("samples_sha256")
        != calculate_file_sha256(path / "samples.jsonl")
    ):
        raise ValueError("Safe-bank batch receipt or checksum differs")
    rows = list(iter_records(path / "samples.jsonl"))
    counts = Counter(row["arc_bin"] for row in rows)
    if (
        len(rows) != receipt.get("accepted_count")
        or dict(counts)
        != {int(key): value for key, value in receipt.get("arc_bin_counts", {}).items()}
        or any(
            type(row["arc_bin"]) is not int
            or not 0 <= row["arc_bin"] < bins
            or row["label"] != "safe"
            or row["validation"]["valid"] is not True
            or row["observation"]["obstacles"]
            for row in rows
        )
    ):
        raise ValueError("Safe-bank batch has invalid rows or counts")
    return receipt, counts


def run_obstacle_free_safe_bank(
    config_path: Path,
    checkpoint: Path,
    output: Path,
    trusted_sha256: str,
    *,
    target: int = 5_000,
    arc_bins: int = 10,
    max_candidates: int = 100_000,
    batch_size: int = 128,
    scene_seed: int = 20261231,
    sampling_seed: int = 20270101,
    steps: int = 32,
    solver: str = "heun",
    signature_count: int = 9,
    threads: int = 4,
    resume: bool = False,
) -> dict:
    """Keep exactly target/arc_bins valid rollouts in each start-arc bin."""
    config, settings = read_configuration(config_path)
    if (
        type(target) is not int
        or not 1 <= target <= 10_000
        or type(arc_bins) is not int
        or not 1 <= arc_bins <= 100
        or target % arc_bins
        or type(max_candidates) is not int
        or not target <= max_candidates <= 200_000
        or type(batch_size) is not int
        or not 4 <= batch_size <= 1_000
        or 0 < max_candidates % batch_size < 4
        or any(
            type(seed) is not int or not 0 <= seed < 2**32
            for seed in (scene_seed, sampling_seed)
        )
        or len({scene_seed, sampling_seed, config.dataset.seed}) != 3
        or type(threads) is not int
        or not 1 <= threads <= 32
        or solver not in {"euler", "heun"}
        or type(resume) is not bool
    ):
        raise ValueError("Invalid safe-bank generation settings")
    nodes = signature_nodes(steps, signature_count)
    if (
        config.vehicle.kind != "velocity_disc"
        or config.vehicle.output != "xy"
        or "track" not in settings
        or not any(g.name == "nominal" and g.side == 0 for g in config.guidance)
    ):
        raise ValueError("Safe bank requires a nominal fixed-track velocity-disc model")
    paths = [path.resolve() for path in (config_path, checkpoint, output)]
    if len(set(paths)) != 3 or any(
        paths[-1] in path.parents or path in paths[-1].parents for path in paths[:-1]
    ):
        raise ValueError("Safe-bank output must be separate from its inputs")
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads):
        model = load_flow_checkpoint(
            checkpoint, expected_sha256=trusted_sha256, device="cpu"
        )
        if (
            model.architecture.track != asdict(TrackSpec(**settings["track"]))
            or model.architecture.horizon != config.planner.horizon
            or not np.isclose(
                model.architecture.dt, config.planner.dt, atol=1e-12, rtol=0
            )
            or dict(model.guidance["nominal"])
            != {
                "side": 0,
                "speed_scale": 1.0,
                "obstacle_index": 0,
            }
        ):
            raise ValueError("Safe-bank configuration differs from frozen model")
        track = track_for(TrackSpec(**settings["track"]))
        guidance = next(g for g in config.guidance if g.name == "nominal")
        scene_config = replace(config, dataset=replace(config.dataset, seed=scene_seed))
        scene_settings = {
            key: value
            for key, value in settings.items()
            if key != "training_guidance_weights"
        }
        plan = {
            "schema": "obstacle-free-safe-bank-plan-v1",
            "feature": "trajectory_signature",
            "config_sha256": calculate_file_sha256(config_path),
            "checkpoint_sha256": trusted_sha256,
            "model_revision": model.revision,
            "source_sha256": calculate_file_sha256(Path(__file__)),
            "signature_source_sha256": calculate_file_sha256(
                Path(run_signature_sampling.__code__.co_filename)
            ),
            "target": target,
            "arc_bins": arc_bins,
            "max_candidates": max_candidates,
            "batch_size": batch_size,
            "scene_seed": scene_seed,
            "sampling_seed": sampling_seed,
            "steps": steps,
            "solver": solver,
            "signature_count": signature_count,
            "signature_nodes": list(nodes),
            "signature_shape": [signature_count, model.codec.dimension],
            "threads": threads,
            "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
        }
        with dataset_lock(output):
            plan_path = output / "plan.json"
            if plan_path.exists():
                if not resume or read_record(plan_path) != plan:
                    raise ValueError(
                        "Existing safe bank differs or --resume was not supplied"
                    )
            elif resume or any(
                item.name != ".writer.lock" for item in output.iterdir()
            ):
                raise ValueError(
                    "New safe-bank output must be empty; resume needs a plan"
                )
            else:
                publish_record(plan_path, plan)
            plan_sha = calculate_file_sha256(plan_path)
            counts = Counter()
            attempted = Counter()
            accepted = 0
            next_index = 0
            quota = target // arc_bins
            with tqdm(
                total=target, desc="Obstacle-free safe signatures", unit="sample"
            ) as progress:
                for number, start in enumerate(range(0, max_candidates, batch_size)):
                    size = min(batch_size, max_candidates - start)
                    batch = _batch_path(output, number)
                    if (batch / "summary.json").exists():
                        receipt, batch_counts = _read_batch(
                            batch, plan_sha, start, size, arc_bins
                        )
                        counts.update(batch_counts)
                        attempted.update(receipt["outcomes"])
                        accepted += receipt["accepted_count"]
                        next_index = start + size
                        progress.update(receipt["accepted_count"])
                        if any(counts[index] > quota for index in range(arc_bins)):
                            raise ValueError("Safe-bank batch exceeds an arc-bin quota")
                        continue
                    if accepted == target:
                        break
                    settings_batch = dict(
                        scene_settings,
                        count=size,
                        start_index=start,
                        total_count=max_candidates,
                    )
                    scenes, _ = run_scene_sampling(settings_batch, scene_config)
                    rows, outcomes, batch_counts = [], Counter(), Counter()
                    for offset, observation in enumerate(scenes):
                        observation["obstacles"] = []
                        scene = Scene.from_record(observation)
                        arc, _ = track.project(np.asarray(scene.initial_state[:2]))
                        arc_bin = min(
                            int(float(arc) / track.length * arc_bins), arc_bins - 1
                        )
                        if counts[arc_bin] + batch_counts[arc_bin] >= quota:
                            continue
                        if validate_initial_scene(scene, config):
                            outcomes["invalid_scene"] += 1
                            continue
                        index = start + offset
                        seed = int(
                            np.random.SeedSequence(
                                sampling_seed, spawn_key=(index,)
                            ).generate_state(1)[0]
                        )
                        context = context_from_scene(scene, config)
                        try:
                            result = run_signature_sampling(
                                model,
                                context,
                                guidance.name,
                                seed=seed,
                                steps=steps,
                                solver=solver,
                                count=signature_count,
                            )
                        except (ValueError, FloatingPointError, OverflowError):
                            outcomes["sampling_failure"] += 1
                            continue
                        physical = label_generated_reference(
                            scene, guidance, config, result.sample.reference
                        )
                        outcomes[physical["label"]] += 1
                        if physical["label"] != "safe":
                            continue
                        rows.append(
                            {
                                "sample_id": f"obstacle-free:{scene_seed}:{scene.scene_id}:seed:{seed}",
                                "scene_id": scene.scene_id,
                                "group_id": f"obstacle-free:{scene_seed}:{scene.group_id}",
                                "observation": observation,
                                "guidance": "nominal",
                                "seed": seed,
                                "physical_fingerprint": physical_fingerprint(
                                    observation
                                ),
                                "sampling_policy": "single_seed_nominal",
                                "arc_bin": arc_bin,
                                "start_arc_m": float(arc),
                                "generated_trajectory": result.sample.reference.tolist(),
                                "signature": result.signature.tolist(),
                                "signature_latent_states": result.states.tolist(),
                                **physical,
                            }
                        )
                        batch_counts[arc_bin] += 1
                    batch.mkdir(parents=True, exist_ok=True)
                    publish_jsonl(batch / "samples.jsonl", rows)
                    receipt = {
                        "schema": "obstacle-free-safe-bank-batch-v1",
                        "plan_sha256": plan_sha,
                        "start_index": start,
                        "candidate_count": size,
                        "accepted_count": len(rows),
                        "arc_bin_counts": dict(batch_counts),
                        "outcomes": dict(outcomes),
                        "samples_sha256": calculate_file_sha256(
                            batch / "samples.jsonl"
                        ),
                    }
                    publish_record(batch / "summary.json", receipt)
                    counts.update(batch_counts)
                    attempted.update(outcomes)
                    accepted += len(rows)
                    next_index = start + size
                    progress.update(len(rows))
                    if accepted == target:
                        break
            summary = {
                "schema": "obstacle-free-safe-bank-v1",
                "status": "complete"
                if accepted == target
                else "insufficient_safe_samples",
                "role": "detection_repair_development",
                "feature": "trajectory_signature",
                "target": target,
                "accepted_count": accepted,
                "arc_bin_counts": {
                    str(index): counts[index] for index in range(arc_bins)
                },
                "arc_bin_edges_m": np.linspace(0, track.length, arc_bins + 1).tolist(),
                "candidate_count": next_index,
                "outcomes": dict(attempted),
                "batch_count": (next_index + batch_size - 1) // batch_size,
                "plan_sha256": plan_sha,
            }
            previous = output / "summary.json"
            if previous.exists() and read_record(previous) != summary:
                raise ValueError(
                    "Completed safe-bank summary differs from validated batches"
                )
            publish_record(previous, summary)
            return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).with_name("safe_training_200k.toml"),
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(".cache/trained-safe-flow")
    )
    parser.add_argument("--sha256", required=True)
    parser.add_argument(
        "--output", type=Path, default=Path(".cache/obstacle-free-safe-bank-5k")
    )
    parser.add_argument("--target", type=int, default=5_000)
    parser.add_argument("--arc-bins", type=int, default=10)
    parser.add_argument("--max-candidates", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--scene-seed", type=int, default=20261231)
    parser.add_argument("--sampling-seed", type=int, default=20270101)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--solver", choices=("euler", "heun"), default="heun")
    parser.add_argument("--signature-count", type=int, default=9)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    summary = run_obstacle_free_safe_bank(
        args.config,
        args.checkpoint,
        args.output,
        args.sha256,
        target=args.target,
        arc_bins=args.arc_bins,
        max_candidates=args.max_candidates,
        batch_size=args.batch_size,
        scene_seed=args.scene_seed,
        sampling_seed=args.sampling_seed,
        steps=args.steps,
        solver=args.solver,
        signature_count=args.signature_count,
        threads=args.threads,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
