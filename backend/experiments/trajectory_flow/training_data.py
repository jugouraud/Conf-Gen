"""Generate and fuse safe, scenario-split vector-field training targets."""

import argparse
import json
from pathlib import Path

from backend.experiments.expert_trajectories.pipeline import (
    read_configuration,
    run_batched_generation,
    run_dataset_fusion,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.storage import digest, read_record


def run_training_data(
    config_path: Path, shards: Path, output: Path, *, batch_scenes: int,
    workers: int, resume: bool,
) -> dict:
    config, settings = read_configuration(config_path)
    if config.planner.generation_method != "procedural" or not config.planner.procedural_first_feasible:
        raise ValueError("Training-data automation requires first-feasible procedural generation")
    if settings.get("training_guidance_weights") != [0.5, 0.25, 0.25]:
        raise ValueError("Training-data automation requires the 50/25/25 guidance mix")
    if type(batch_scenes) is not int or not 4 <= batch_scenes < settings["count"]:
        raise ValueError("Use at least two shards with four or more scenes each")
    if shards.resolve() == output.resolve() or shards.resolve().is_relative_to(output.resolve()) or output.resolve().is_relative_to(shards.resolve()):
        raise ValueError("Shard and fused output directories must be separate")
    summary_path = output / "summary.json"
    if summary_path.exists():
        if not resume:
            raise ValueError("Fused output exists; use --resume or a fresh output")
        summary = read_record(summary_path)
        manifest = read_record(output / "frozen.json")
        status = read_record(output / "status.json")
        if (status.get("state") != "complete"
                or status.get("summary_sha256") != calculate_file_sha256(summary_path)
                or manifest["dataset_id"] != summary["dataset_id"]
                or digest(manifest["config"]) != digest(config.to_record())):
            raise ValueError("Existing fused dataset differs from this configuration")
    else:
        run_batched_generation(config_path, shards, batch_scenes=batch_scenes,
                               workers=workers, resume=resume)
        summary = run_dataset_fusion(shards, output)
    metrics = summary["metrics"]
    if metrics["scenes"] != settings["count"]:
        raise ValueError("Fused scene count differs from configured count")
    if sum(metrics["split_groups"].values()) != settings["count"]:
        raise ValueError("Scenario groups are missing from fused split assignment")
    return {
        "dataset_id": summary["dataset_id"],
        "scenes": metrics["scenes"],
        "validated_targets": metrics["validated_targets"],
        "target_shortfall": settings["count"] - metrics["validated_targets"],
        "safety_counts": {"safe": metrics["validated_targets"], "unsafe": 0},
        "rejected_scenes": metrics["rejected_scenes"],
        "scenario_rejection_rate": metrics["rejected_scenes"] / metrics["scenes"],
        "trajectory_rejection_rate": 1 - metrics["validated_targets"] / metrics["scenes"],
        "attempt_acceptance_rate": metrics["attempt_acceptance_rate"],
        "failure_counts": metrics["failure_counts"],
        "guidance_counts": metrics["guidance_counts"],
        "split_targets": metrics["split_targets"],
        "split_groups": metrics["split_groups"],
        "output": str(output),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("safe_training_200k.toml"))
    parser.add_argument("--shards", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-scenes", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(run_training_data(
        args.config, args.shards, args.output, batch_scenes=args.batch_scenes,
        workers=args.workers, resume=args.resume,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
