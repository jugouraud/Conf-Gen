"""Generate independent scenario-only development, calibration and test sets."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.scenes import Scene
from backend.src.expert.storage import digest, publish_jsonl, publish_record
from backend.src.expert.validate import validate_initial_scene

ROLES = ("development", "calibration", "final_test")


def run_scenario_suite(
    config_path: Path, output: Path, *, counts: tuple[int, int, int], base_seed: int,
) -> dict:
    config, settings = read_configuration(config_path)
    if (len(counts) != 3 or any(type(count) is not int or not 4 <= count <= 200_000
                                for count in counts)):
        raise ValueError("Each scenario partition needs 4..200000 scenarios")
    if type(base_seed) is not int or not 0 <= base_seed <= 2**32 - 3:
        raise ValueError("Base seed must allow three distinct uint32 streams")
    seeds = tuple(base_seed + offset for offset in range(3))
    if config.dataset.seed in seeds:
        raise ValueError("Scenario suite seed overlaps the training configuration")
    if output.exists():
        raise ValueError("Scenario suite output must be new")
    reports, rows_by_role, seen_physical = {}, {}, set()
    for role, count, seed in zip(ROLES, counts, seeds, strict=True):
        role_config = replace(config, dataset=replace(config.dataset, seed=seed))
        scenes, source = run_scene_sampling(dict(settings, count=count), role_config)
        guidance_indices = source.pop("_guidance_indices", None)
        if guidance_indices is None:
            raise ValueError("Scenario suite requires one frozen guidance per scene")
        rows, rejected = [], Counter()
        for scene_row, guidance_index in zip(scenes, guidance_indices, strict=True):
            scene = Scene.from_record(scene_row)
            reasons = validate_initial_scene(scene, role_config)
            if reasons:
                rejected.update(reasons)
                continue
            guidance = role_config.guidance[guidance_index]
            physical_id = digest({
                "start": scene_row["initial_state"],
                "velocity": scene_row["initial_velocity"],
                "goal": scene_row["goal"],
                "obstacles": [(item["centers"][0], item["radius"])
                              for item in scene_row["obstacles"]],
                "guidance": guidance.name,
            })
            if physical_id in seen_physical:
                raise ValueError("Physical scenario leaked across role partitions")
            seen_physical.add(physical_id)
            rows.append({
                "scenario_id": f"{role}:{scene.scene_id}",
                "group_id": f"{role}:{scene.group_id}",
                "observation": scene_row,
                "guidance": guidance.name,
                "physical_fingerprint": physical_id,
            })
        rows_by_role[role] = rows
        reports[role] = {
            "seed": seed, "sampled_scenarios": count,
            "validated_scenarios": len(rows),
            "rejection_rate": (count - len(rows)) / count,
            "rejection_reasons": dict(rejected),
            "guidance_counts": dict(Counter(row["guidance"] for row in rows)),
            "obstacle_count_distribution": dict(Counter(
                str(len(row["observation"]["obstacles"])) for row in rows
            )),
            "source": source,
        }
    output.mkdir(parents=True)
    for role, rows in rows_by_role.items():
        publish_jsonl(output / role / "scenes.jsonl", rows)
    report = {
        "schema": "trajectory-flow-scenario-suite-v1",
        "training_config": str(config_path),
        "config_sha256": calculate_file_sha256(config_path),
        "training_config_seed": config.dataset.seed,
        "roles": reports,
        "cross_role_duplicate_physical_scenarios": 0,
        "intended_use": "Development selects repair rules; calibration and final test remain separate.",
        "artifacts": {
            role: calculate_file_sha256(output / role / "scenes.jsonl") for role in ROLES
        },
    }
    publish_record(output / "summary.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("safe_training_200k.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development-count", type=int, default=4096)
    parser.add_argument("--calibration-count", type=int, default=4096)
    parser.add_argument("--test-count", type=int, default=4096)
    parser.add_argument("--base-seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    print(json.dumps(run_scenario_suite(
        args.config, args.output,
        counts=(args.development_count, args.calibration_count, args.test_count),
        base_seed=args.base_seed,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
