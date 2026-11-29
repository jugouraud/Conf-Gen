"""Generate, independently validate, or summarize an offline expert dataset."""

import argparse
import json
import subprocess
import sys
import tomllib
from pathlib import Path

from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.src.expert.audit import run_dataset_validation
from backend.src.expert.config import ExpertConfig
from backend.src.expert.fusion import fuse_expert_datasets
from backend.src.expert.pipeline import (
    run_existing_expert_pipeline,
    run_expert_pipeline,
)
from backend.src.expert.storage import (
    MAX_EXPERT_TRAJECTORIES,
    dataset_lock,
    digest,
    publish_record,
    read_record,
)


def read_configuration(path: Path) -> tuple[ExpertConfig, dict]:
    with path.open("rb") as stream:
        data = stream.read(128 * 1024 + 1)
    if len(data) > 128 * 1024:
        raise ValueError("Configuration exceeds 128 KiB")
    record = tomllib.loads(data.decode("utf-8"))
    scenes = record.pop("scenes")
    return ExpertConfig.from_record(record), scenes


def run_dataset_generation(
    config_path: Path,
    output: Path,
    *,
    scenes_path: Path | None = None,
    resume: bool = False,
    workers: int | None = None,
    scene_count: int | None = None,
    scene_start: int = 0,
    scene_total: int | None = None,
) -> dict:
    """Generate one expert dataset from a configuration-owned scene distribution."""
    if resume and scene_count is None and (output / "frozen.json").is_file():
        return run_existing_expert_pipeline(output, workers=workers)
    config, settings = read_configuration(config_path)
    if scene_count is not None:
        if type(scene_count) is not int or scene_count < 4:
            raise ValueError("scene_count must be an integer of at least four")
        settings = dict(settings, count=scene_count)
    if type(scene_start) is not int or scene_start < 0:
        raise ValueError("scene_start must be a nonnegative integer")
    if scene_total is None:
        if scene_start:
            raise ValueError("scene_start requires scene_total")
    else:
        if type(scene_total) is not int or scene_total < settings["count"]:
            raise ValueError("scene_total must cover the requested scene count")
        settings = dict(settings, start_index=scene_start, total_count=scene_total)
    scenes, source = run_scene_sampling(settings, config, scenes_path)
    return run_expert_pipeline(
        config, scenes, output, resume=resume, workers=workers, scene_source=source,
        scene_index_offset=scene_start,
    )


def run_batched_generation(
    config_path: Path, output: Path, *, batch_scenes: int = 1000,
    workers: int = 1, resume: bool = False,
) -> None:
    """Generate sequential shards in fresh processes, without importing training."""
    config, settings = read_configuration(config_path)
    total = settings["count"]
    if "track" not in settings:
        raise ValueError("Batched generation requires fixed-circuit scenes")
    if type(total) is not int or not 4 <= total <= MAX_EXPERT_TRAJECTORIES:
        raise ValueError("Invalid total scene count")
    if type(batch_scenes) is not int or not 4 <= batch_scenes <= MAX_EXPERT_TRAJECTORIES:
        raise ValueError("batch_scenes must be in 4..200000")
    if 0 < total % batch_scenes < 4:
        raise ValueError("Final batch needs at least four scenes; choose another batch size")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be in 1..16")
    plan = {"config": config.to_record(), "scenes": settings, "batch_scenes": batch_scenes}
    # One coordinator owns the batch layout; individual children own their datasets.
    with dataset_lock(output):
        plan_path = output / "batches.json"
        if plan_path.exists():
            if not resume or digest(read_record(plan_path)) != digest(plan):
                raise ValueError("Existing batch plan differs or --resume was not supplied")
        else:
            publish_record(plan_path, plan)
        for index, start in enumerate(range(0, total, batch_scenes), start=1):
            count = min(batch_scenes, total - start)
            batch_output = output / f"batch-{index:03d}"
            print(f"Batch {index}: scenes {start}..{start + count - 1}, seed {config.dataset.seed}",
                  flush=True)
            command = [
                sys.executable, "-m", "backend.experiments.expert_trajectories.pipeline",
                "generate", "--config", str(config_path.resolve()),
                "--output", str(batch_output.resolve()),
                "--workers", str(workers), "--scene-count", str(count),
                "--scene-start", str(start), "--scene-total", str(total),
            ]
            if resume and (batch_output / "frozen.json").is_file():
                command.append("--resume")
            # Inherit output instead of retaining all child logs in the coordinator.
            subprocess.run(command, check=True)


def run_dataset_fusion(shard_root: Path, output: Path) -> dict:
    """Fuse every batch shard below ``shard_root`` into one dataset artifact."""
    print(f"[fuse] discovering completed shards under {shard_root}", flush=True)
    if not shard_root.is_dir():
        raise ValueError(f"Shard root does not exist or is not a directory: {shard_root}")
    datasets = tuple(sorted(path for path in shard_root.glob("batch-*") if path.is_dir()))
    if len(datasets) < 2:
        raise ValueError(f"Expected at least two batch-* shard directories under {shard_root}")
    print(
        f"[fuse] found {len(datasets):,} shard directories; output is {output}",
        flush=True,
    )
    return fuse_expert_datasets(datasets, output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.toml")
    )
    generate.add_argument("--scenes", type=Path)
    generate.add_argument("--workers", type=int)
    generate.add_argument("--resume", action="store_true")
    generate.add_argument("--scene-count", type=int)
    generate.add_argument("--scene-start", type=int, default=0)
    generate.add_argument("--scene-total", type=int)
    batches = commands.add_parser("generate-batches")
    batches.add_argument(
        "--config", type=Path,
        default=Path(__file__).parents[1] / "trajectory_flow" / "safe_training_200k.toml",
    )
    batches.add_argument("--batch-scenes", type=int, default=1000)
    batches.add_argument("--workers", type=int, default=1)
    batches.add_argument("--resume", action="store_true")
    fuse = commands.add_parser("fuse")
    fuse.add_argument("--input-root", type=Path, required=True)
    fuse.add_argument("--output", type=Path, required=True)
    for subcommand in (
        generate,
        batches,
        commands.add_parser("validate"),
        commands.add_parser("summary"),
    ):
        subcommand.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "generate-batches":
        run_batched_generation(
            args.config, args.output, batch_scenes=args.batch_scenes,
            workers=args.workers, resume=args.resume,
        )
        return 0
    if args.command == "generate":
        report = run_dataset_generation(
            args.config, args.output, scenes_path=args.scenes,
            resume=args.resume, workers=args.workers,
            scene_count=args.scene_count, scene_start=args.scene_start,
            scene_total=args.scene_total,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["status"] == "complete" else 1
    if args.command == "fuse":
        report = run_dataset_fusion(args.input_root, args.output)
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["status"] == "complete" else 1
    if not args.output.is_dir():
        raise ValueError("Dataset directory does not exist")
    with dataset_lock(args.output):
        validation = run_dataset_validation(args.output)
        result = (
            validation
            if args.command == "validate"
            else read_record(args.output / "summary.json")
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
