"""Build resumable development pairs from hard, feasible Silverstone scenes.

Each pair uses one context/guidance and two different frozen-model seeds. The
seed search stops at the first physically valid and failed trajectories, with a
finite per-scene budget. This deliberately selected set is not a natural test
distribution or a conformal calibration set.
"""

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.experiments.trajectory_flow.bank_data import label_generated_reference
from backend.experiments.trajectory_flow.build_safe_signature_bank import (
    evaluate_signature_bank,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Example, ProbeBank
from backend.src.control.model import TorchTrajectoryAdapter
from backend.src.control.probes import run_probe_construction
from backend.src.expert.config import ExpertConfig, Guidance
from backend.src.expert.pipeline import run_expert_pipeline
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import (
    MAX_DATASET_JSONL_BYTES,
    MAX_JSON_BYTES,
    dataset_lock,
    digest,
    parse_json,
    publish_jsonl,
    publish_record,
    read_record,
)
from backend.src.expert.track import TrackSpec
from backend.src.trajectory_flow.data import context_from_target
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import load_flow_checkpoint

DEFAULT_CONFIG = Path(__file__).with_name("challenging_paired_10k.toml")
TRAINING_CONFIG = Path(__file__).with_name("safe_training_200k.toml")


def _seed_stream(base_seed: int, scene_index: int, limit: int):
    """Give each scene a reproducible, distinct random seed sequence."""
    rng = np.random.default_rng(np.random.SeedSequence(base_seed, spawn_key=(scene_index,)))
    seen = set()
    while len(seen) < limit:
        seed = int(rng.integers(0, 2**32, dtype=np.uint32))
        if seed not in seen:
            seen.add(seed)
            yield seed


def _search_pair(
    model, context, scene: Scene, guidance: Guidance, config: ExpertConfig,
    *, scene_index: int, base_seed: int, max_seeds: int, steps: int, solver: str,
) -> tuple[dict | None, Counter]:
    """Stop at the first observed valid and failed model trajectories."""
    selected: dict[str, dict] = {}
    counts: Counter = Counter()
    for seed in _seed_stream(base_seed, scene_index, max_seeds):
        try:
            path = run_flow_sampling(
                model, context, guidance.name, seed=seed, steps=steps, solver=solver,
            ).reference
            label = label_generated_reference(scene, guidance, config, path)
        except (ValueError, FloatingPointError, OverflowError):
            counts["sampling_failure"] += 1
            continue
        counts[label["label"]] += 1
        role = "valid" if label["label"] == "safe" else "failed"
        selected.setdefault(role, {"seed": seed, "path": path, "label": label})
        if len(selected) == 2:
            return selected, counts
    return None, counts


def _sample_record(model, context, guidance: str, role: str,
                   item: dict, context_id: str) -> dict:
    path = item["path"]
    with torch.inference_mode():
        latent = model.normalize(
            torch.as_tensor(path[None], dtype=torch.float32), [context],
        )[0]
        effect = (
            model.drift(latent, 1.0, context, guidance)
            - model.baseline(latent, 1.0)
        )
    return {
        "sample_id": f"{context_id}:seed:{item['seed']}",
        "role": role,
        "seed": item["seed"],
        "generated_trajectory": path.tolist(),
        "trajectory_residual": latent[4:].detach().cpu().numpy().tolist(),
        "trajectory_drift_effect": effect.detach().cpu().numpy().tolist(),
        **item["label"],
    }


def _completed_scenarios(path: Path, config: ExpertConfig, start: int, count: int,
                         maximum: int) -> dict | None:
    summary_path = path / "summary.json"
    if not summary_path.is_file():
        return None
    summary = read_record(summary_path)
    status = read_record(path / "status.json")
    manifest = read_record(path / "frozen.json")
    source = manifest["scene_source"]
    if (
        status.get("state") != "complete"
        or status.get("summary_sha256") != calculate_file_sha256(summary_path)
        or summary.get("dataset_id") != manifest.get("dataset_id")
        or summary.get("artifacts", {}).get("frozen.json")
        != calculate_file_sha256(path / "frozen.json")
        or digest(manifest.get("config")) != digest(config.to_record())
        or source.get("seed") != config.dataset.seed
        or source.get("settings", {}).get("start_index", 0) != start
        or source["settings"].get("count") != count
        or source["settings"].get("total_count", count) != maximum
    ):
        raise ValueError("Completed scenario batch differs from the requested run")
    return summary


def _prepare_probes(
    output: Path, config: ExpertConfig, settings: dict, model, *,
    seed: int, scene_count: int, count: int, workers: int, training_dataset_id: str,
) -> tuple[ProbeBank, dict]:
    """Freeze probes from a separate validated scenario stream once per run."""
    probe_config = replace(config, dataset=replace(config.dataset, seed=seed))
    probe_settings = dict(settings, count=scene_count)
    scenes, source = run_scene_sampling(probe_settings, probe_config)
    scenario_path = output / "probe_scenarios"
    scenario_summary = _completed_scenarios(
        scenario_path, probe_config, 0, scene_count, scene_count,
    )
    if scenario_summary is None:
        scenario_summary = run_expert_pipeline(
            probe_config, scenes, scenario_path,
            resume=(scenario_path / "frozen.json").is_file(),
            workers=workers, scene_source=source,
        )
    if (scenario_summary["status"] != "complete"
            or scenario_summary["dataset_id"] == training_dataset_id):
        raise ValueError("Independent probe scenarios did not complete")
    summary_path = output / "probe_summary.json"
    artifact_path = output / "probes.npz"
    if summary_path.exists():
        record = read_record(summary_path)
        if (
            record.get("schema") != "challenging-paired-probes-v1"
            or record.get("model_revision") != model.revision
            or record.get("scenario_dataset_id") != scenario_summary["dataset_id"]
            or record.get("scenario_summary_sha256")
            != calculate_file_sha256(scenario_path / "summary.json")
            or record.get("probes_sha256") != calculate_file_sha256(artifact_path)
        ):
            raise ValueError("Completed probe artifact differs from its source")
        with np.load(artifact_path, allow_pickle=False) as archive:
            if set(archive.files) != {"states", "times", "episodes"}:
                raise ValueError("Unexpected fixed-probe artifact")
            probes = ProbeBank(
                archive["states"], archive["times"],
                tuple(archive["episodes"].astype(str).tolist()), model.revision,
            )
        if len(probes.states) != count or probes.states.shape[1] != model.codec.dimension:
            raise ValueError("Fixed probes differ from the requested model and count")
        return probes, record

    rows = list(_training_rows(
        scenario_path, scenario_summary["dataset_id"],
    ))[:count + 3]
    if len(rows) < count + 3:
        raise ValueError("Probe stream has too few validated reference contexts")
    examples = []
    for row in rows:
        context, _, track = context_from_target(
            row, model.architecture.horizon, model.architecture.dt,
            scenario_summary["dataset_id"],
        )
        if track != model.architecture.track:
            raise ValueError("Probe circuit differs from frozen model")
        context = replace(
            context, episode=f"{scenario_summary['dataset_id']}:{context.episode}",
        )
        examples.append(Example(context, row["guidance"]["name"], True))
    groups = {
        "reference": examples[:count],
        "detector_calibration": [examples[count]],
        "output_calibration": [examples[count + 1]],
        "test": [examples[count + 2]],
    }
    adapter = TorchTrajectoryAdapter(model, model.revision, device="cpu")
    probes = run_probe_construction(
        adapter, groups, count=count, steps=32, seed=seed + 1,
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output, prefix=".probes-", suffix=".npz", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(
                stream, states=probes.states, times=probes.times,
                episodes=np.asarray(probes.episodes, dtype="U"),
            )
        os.replace(temporary, artifact_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    record = {
        "schema": "challenging-paired-probes-v1",
        "model_revision": model.revision,
        "scenario_seed": seed,
        "scenario_dataset_id": scenario_summary["dataset_id"],
        "scenario_summary_sha256": calculate_file_sha256(scenario_path / "summary.json"),
        "probe_count": count,
        "probes_sha256": calculate_file_sha256(artifact_path),
    }
    publish_record(summary_path, record)
    return probes, record


def _training_rows(path: Path, dataset_id: str):
    seen = set()
    with (path / "splits" / "train.jsonl").open("rb") as stream:
        while line := stream.readline(MAX_JSON_BYTES + 1):
            row = parse_json(line)
            if (
                not isinstance(row, dict)
                or row.get("schema") != "expert-target-v1"
                or row.get("dataset_id") != dataset_id
                or row.get("split") != "train"
                or row.get("usage") != "expert_training_target"
                or row.get("validation", {}).get("valid") is not True
                or row.get("scene_id") in seen
            ):
                raise ValueError("Scenario batch contains an invalid or duplicate target")
            seen.add(row["scene_id"])
            yield row


def _batch_result(path: Path, scenario_path: Path, plan_sha: str,
                  start: int, count: int) -> dict | None:
    summary_path = path / "summary.json"
    if not summary_path.is_file():
        return None
    record = read_record(summary_path)
    if (
        record.get("plan_sha256") != plan_sha
        or record.get("start_index") != start
        or record.get("sampled_scenes") != count
        or record.get("pairs_sha256") != calculate_file_sha256(path / "pairs.jsonl")
        or record.get("scenario_summary_sha256")
        != calculate_file_sha256(scenario_path / "summary.json")
    ):
        raise ValueError("Completed pair batch differs from the requested run")
    return record


def _publish_all_pairs(output: Path, reports: list[dict]) -> str:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=output, prefix=".pairs-", suffix=".tmp", delete=False,
        ) as destination:
            temporary = Path(destination.name)
            total_bytes = 0
            for index, report in enumerate(reports, start=1):
                source = output / "batches" / f"batch-{index:04d}" / "pairs.jsonl"
                total_bytes += source.stat().st_size
                if total_bytes > MAX_DATASET_JSONL_BYTES:
                    raise ValueError("Paired dataset exceeds the JSONL byte budget")
                with source.open("rb") as stream:
                    shutil.copyfileobj(stream, destination)
        os.replace(temporary, output / "pairs.jsonl")
        return calculate_file_sha256(output / "pairs.jsonl")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_challenging_paired_data(
    config_path: Path, checkpoint: Path, output: Path,
    trusted_sha256: str, *, target_pairs: int = 10_000, batch_scenes: int = 500,
    max_seeds: int = 64, sampling_seed: int = 20261211, steps: int = 32,
    solver: str = "heun", workers: int = 2, probe_seed: int = 20261209,
    probe_scenes: int = 256, probe_count: int = 32, resume: bool = False,
) -> dict:
    """Generate hard scenes until exactly target_pairs are committed or budget ends."""
    config, settings = read_configuration(config_path)
    baseline, baseline_scenes = read_configuration(TRAINING_CONFIG)
    maximum = settings["count"]
    if (
        type(target_pairs) is not int or not 1 <= target_pairs <= maximum
        or type(batch_scenes) is not int or not 4 <= batch_scenes <= maximum
        or maximum % batch_scenes
        or type(max_seeds) is not int or not 2 <= max_seeds <= 256
        or type(sampling_seed) is not int or not 0 <= sampling_seed < 2**32
        or type(steps) is not int or not 1 <= steps <= 256
        or solver not in {"euler", "heun"}
        or type(workers) is not int or not 1 <= workers <= 16
        or type(probe_seed) is not int or not 0 <= probe_seed < 2**32 - 1
        or probe_seed in {config.dataset.seed, baseline.dataset.seed}
        or type(probe_scenes) is not int or not 16 <= probe_scenes <= 4096
        or type(probe_count) is not int or not 1 <= probe_count <= probe_scenes - 3
        or type(resume) is not bool
    ):
        raise ValueError("Invalid bounded paired-generation settings")
    if (
        config.vehicle != baseline.vehicle
        or settings["track"] != baseline_scenes["track"]
        or settings["obstacle_radius_range"] != baseline_scenes["obstacle_radius_range"]
        or (config.planner.horizon, config.planner.dt,
            config.planner.required_clearance) != (
                baseline.planner.horizon, baseline.planner.dt,
                baseline.planner.required_clearance,
            )
        or config.dataset.seed == baseline.dataset.seed
        or config.planner.generation_method != "procedural"
        or not config.planner.procedural_first_feasible
        or config.guidance != baseline.guidance
    ):
        raise ValueError("Hard scenes must retain the trained physical and guidance contracts")
    paths = [path.resolve() for path in (config_path, checkpoint, output)]
    if len(set(paths)) != len(paths) or any(
        paths[-1] in path.parents or path in paths[-1].parents for path in paths[:-1]
    ):
        raise ValueError("Paired output must be separate from all inputs")
    metadata = read_record(checkpoint / "metadata.json")
    model = load_flow_checkpoint(checkpoint, expected_sha256=trusted_sha256, device="cpu")
    if (
        model.architecture.track != asdict(TrackSpec(**settings["track"]))
        or model.architecture.horizon != config.planner.horizon
        or not np.isclose(model.architecture.dt, config.planner.dt, atol=1e-12, rtol=0)
    ):
        raise ValueError("Hard-scene configuration differs from frozen model")
    if any(
        guidance.name not in model.guidance
        or dict(model.guidance[guidance.name]) != {
            "side": guidance.side,
            "speed_scale": guidance.speed_scale,
            "obstacle_index": guidance.obstacle_index,
        }
        for guidance in config.guidance
    ):
        raise ValueError("Hard-scene guidance differs from frozen model")
    plan = {
        "schema": "challenging-paired-plan-v1",
        "config_sha256": calculate_file_sha256(config_path),
        "training_config_sha256": calculate_file_sha256(TRAINING_CONFIG),
        "source_sha256": calculate_file_sha256(Path(__file__)),
        "checkpoint_sha256": trusted_sha256,
        "model_revision": model.revision,
        "training_dataset_id": metadata["dataset_id"],
        "probe_seed": probe_seed,
        "probe_scenes": probe_scenes,
        "probe_count": probe_count,
        "target_pairs": target_pairs,
        "max_candidate_scenes": maximum,
        "batch_scenes": batch_scenes,
        "max_seeds_per_scene": max_seeds,
        "sampling_seed": sampling_seed,
        "steps": steps,
        "solver": solver,
        "workers": workers,
    }
    plan_sha = digest(plan)
    with dataset_lock(output):
        plan_path = output / "plan.json"
        if plan_path.exists():
            if not resume or read_record(plan_path) != plan:
                raise ValueError("Existing paired run differs or --resume was not supplied")
        elif resume or any(item.name != ".writer.lock" for item in output.iterdir()):
            raise ValueError("Resume needs a matching plan; new output must be empty")
        else:
            publish_record(plan_path, plan)
        summary_path = output / "summary.json"
        if summary_path.exists():
            summary = read_record(summary_path)
            if summary.get("pairs_sha256") != calculate_file_sha256(output / "pairs.jsonl"):
                raise ValueError("Completed paired output checksum differs")
            return summary

        probes, probe_summary = _prepare_probes(
            output, config, settings, model, seed=probe_seed,
            scene_count=probe_scenes, count=probe_count, workers=workers,
            training_dataset_id=metadata["dataset_id"],
        )

        reports = []
        total_pairs = 0
        with tqdm(total=target_pairs, desc="Valid/failed pairs", unit="pair",
                  dynamic_ncols=True) as pair_progress, tqdm(
            total=maximum, desc="Candidate scenes", unit="scene", dynamic_ncols=True,
        ) as scene_progress:
            for start in range(0, maximum, batch_scenes):
                if total_pairs == target_pairs:
                    break
                count = min(batch_scenes, maximum - start)
                number = start // batch_scenes + 1
                scenario_path = output / "scenarios" / f"batch-{number:04d}"
                pair_path = output / "batches" / f"batch-{number:04d}"
                previous = _batch_result(pair_path, scenario_path, plan_sha, start, count)
                if previous is not None:
                    reports.append(previous)
                    total_pairs += previous["pairs"]
                    pair_progress.update(previous["pairs"])
                    scene_progress.update(count)
                    continue

                batch_settings = dict(
                    settings, count=count, start_index=start, total_count=maximum,
                )
                scenes, source = run_scene_sampling(batch_settings, config)
                scenario_summary = _completed_scenarios(
                    scenario_path, config, start, count, maximum,
                )
                if scenario_summary is None:
                    scenario_summary = run_expert_pipeline(
                        config, scenes, scenario_path,
                        resume=(scenario_path / "frozen.json").is_file(),
                        workers=workers, scene_source=source,
                        scene_index_offset=start,
                    )
                if scenario_summary["status"] != "complete":
                    raise ValueError("Scenario batch did not complete")
                if scenario_summary["dataset_id"] in {
                    metadata["dataset_id"], probe_summary["scenario_dataset_id"],
                }:
                    raise ValueError("Hard scenes overlap training or probe scenarios")

                rows, examples = [], []
                labels, guidance_counts = Counter(), Counter()
                evaluated = 0
                for row in _training_rows(scenario_path, scenario_summary["dataset_id"]):
                    if total_pairs + len(rows) == target_pairs:
                        break
                    guidance = Guidance(**row["guidance"])
                    if (guidance not in config.guidance
                            or guidance.name not in model.guidance
                            or dict(model.guidance[guidance.name]) != {
                        key: row["guidance"][key]
                        for key in ("side", "speed_scale", "obstacle_index")
                    }):
                        raise ValueError("Hard-scene guidance differs from frozen model")
                    context, _, track = context_from_target(
                        row, model.architecture.horizon, model.architecture.dt,
                        scenario_summary["dataset_id"],
                    )
                    if track != model.architecture.track:
                        raise ValueError("Hard-scene circuit differs from frozen model")
                    scene = Scene.from_record(row["observation"])
                    evaluated += 1
                    selected, counts = _search_pair(
                        model, context, scene, guidance, config,
                        scene_index=int(row["scene_id"].rsplit("-", 1)[1]),
                        base_seed=sampling_seed, max_seeds=max_seeds,
                        steps=steps, solver=solver,
                    )
                    labels.update(counts)
                    if selected is None:
                        continue
                    context_id = (
                        f"{scenario_summary['dataset_id']}:{row['scene_id']}:{guidance.name}"
                    )
                    rows.append({
                        "context_id": context_id,
                        "scene_id": row["scene_id"],
                        "group_id": row["group_id"],
                        "scenario_dataset_id": scenario_summary["dataset_id"],
                        "observation": row["observation"],
                        "guidance": row["guidance"],
                        "sampling_policy": "adaptive_nominal",
                        "seed_attempts": sum(counts.values()),
                        "observed_label_counts": dict(counts),
                        "valid": _sample_record(
                            model, context, guidance.name, "valid", selected["valid"],
                            context_id,
                        ),
                        "failed": _sample_record(
                            model, context, guidance.name, "failed", selected["failed"],
                            context_id,
                        ),
                    })
                    examples.append(Example(context, guidance.name, True))
                    guidance_counts[guidance.name] += 1
                    pair_progress.update(1)
                    pair_progress.set_postfix(batch=number, attempted=evaluated)
                if rows:
                    signatures = evaluate_signature_bank(model, probes, examples, batch_size=64)
                    for pair, signature in zip(rows, signatures, strict=True):
                        pair["probe_signature"] = signature.tolist()
                        pair["signature_scope"] = "conditioning; seed-independent"
                pair_path.mkdir(parents=True, exist_ok=True)
                publish_jsonl(pair_path / "pairs.jsonl", rows)
                report = {
                    "schema": "challenging-paired-batch-v1",
                    "plan_sha256": plan_sha,
                    "start_index": start,
                    "sampled_scenes": count,
                    "feasible_train_targets": scenario_summary["metrics"]["split_targets"]["train"],
                    "validated_targets": scenario_summary["metrics"]["validated_targets"],
                    "rejected_scenes": scenario_summary["metrics"]["rejected_scenes"],
                    "evaluated_contexts": evaluated,
                    "pairs": len(rows),
                    "guidance_counts": dict(guidance_counts),
                    "sample_label_counts": dict(labels),
                    "scenario_dataset_id": scenario_summary["dataset_id"],
                    "scenario_summary_sha256": calculate_file_sha256(
                        scenario_path / "summary.json"
                    ),
                    "pairs_sha256": calculate_file_sha256(pair_path / "pairs.jsonl"),
                }
                publish_record(pair_path / "summary.json", report)
                reports.append(report)
                total_pairs += len(rows)
                scene_progress.update(count)

        final_sha = _publish_all_pairs(output, reports)
        counts = Counter()
        directions = Counter()
        for report in reports:
            counts.update(report["sample_label_counts"])
            directions.update(report["guidance_counts"])
        summary = {
            "schema": "challenging-paired-development-v1",
            "status": "complete" if total_pairs == target_pairs else "insufficient_pairs",
            "role": "detection_repair_development",
            "target_pairs": target_pairs,
            "completed_pairs": total_pairs,
            "sampled_scenes": sum(report["sampled_scenes"] for report in reports),
            "feasible_train_targets": sum(report["feasible_train_targets"] for report in reports),
            "validated_targets": sum(report["validated_targets"] for report in reports),
            "rejected_scenes": sum(report["rejected_scenes"] for report in reports),
            "scenario_rejection_rate": (
                sum(report["rejected_scenes"] for report in reports)
                / sum(report["sampled_scenes"] for report in reports)
            ),
            "trajectory_rejection_rate": 1 - (
                sum(report["validated_targets"] for report in reports)
                / sum(report["sampled_scenes"] for report in reports)
            ),
            "completed_pair_rate_per_sampled_scene": total_pairs / sum(
                report["sampled_scenes"] for report in reports
            ),
            "evaluated_contexts": sum(report["evaluated_contexts"] for report in reports),
            "pair_guidance_counts": dict(directions),
            "sample_label_counts": dict(counts),
            "unpaired_contexts": sum(report["evaluated_contexts"] - report["pairs"]
                                     for report in reports),
            "batch_count": len(reports),
            "scenario_dataset_ids": [report["scenario_dataset_id"] for report in reports],
            "probe_scenario_dataset_id": probe_summary["scenario_dataset_id"],
            "probes_sha256": probe_summary["probes_sha256"],
            "plan_sha256": calculate_file_sha256(plan_path),
            "pairs_sha256": final_sha,
            "selection": "first valid and first failed model trajectories within a bounded random seed stream",
            "natural_failure_distribution": False,
            "fixed_probe_scope": "conditioning-level; identical for both pair members",
            "leace_physical_safety_guarantee": False,
        }
        publish_record(summary_path, summary)
        return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=Path(".cache/trained-safe-flow"))
    parser.add_argument("--probe-seed", type=int, default=20261209)
    parser.add_argument("--probe-scenes", type=int, default=256)
    parser.add_argument("--probe-count", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--target-pairs", type=int, default=10_000)
    parser.add_argument("--batch-scenes", type=int, default=500)
    parser.add_argument("--max-seeds", type=int, default=64)
    parser.add_argument("--sampling-seed", type=int, default=20261211)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--solver", choices=("euler", "heun"), default="heun")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    summary = run_challenging_paired_data(
        args.config, args.checkpoint, args.output,
        args.sha256, target_pairs=args.target_pairs, batch_scenes=args.batch_scenes,
        max_seeds=args.max_seeds, sampling_seed=args.sampling_seed,
        steps=args.steps, solver=args.solver, workers=args.workers,
        probe_seed=args.probe_seed, probe_scenes=args.probe_scenes,
        probe_count=args.probe_count,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
