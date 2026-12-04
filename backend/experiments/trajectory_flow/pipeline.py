"""Train one frozen trajectory flow model on the completed safe dataset."""

import argparse
import json
import tomllib
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from backend.src.common.storage import write_json
from backend.src.trajectory_flow.data import run_training_preparation
from backend.src.trajectory_flow.evaluate import run_flow_evaluation
from backend.src.trajectory_flow.model import FlowArchitecture
from backend.src.trajectory_flow.train import TrainingSettings, run_flow_training


def read_configuration(path: Path) -> tuple[FlowArchitecture, TrainingSettings, dict]:
    with path.open("rb") as stream:
        raw = stream.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024:
        raise ValueError("Training config exceeds 128 KiB")
    config = tomllib.loads(raw.decode("utf-8"))
    if set(config) != {"model", "training", "evaluation"}:
        raise ValueError("Expected model, training and evaluation sections")
    for name, cls in (("model", FlowArchitecture), ("training", TrainingSettings)):
        allowed = {f.name for f in fields(cls)}
        optional = (
            {"rollout_focus_weight", "rollout_clearance_weight",
             "rollout_steps", "rollout_batch_size"} | {key for key in allowed if key.startswith("dynamic_")}
            if name == "training" else {"track_baseline"}
        )
        if set(config[name]) - allowed or not (allowed - optional) <= set(config[name]):
            raise ValueError(f"Missing/unknown {name} settings")
    eval_config = config["evaluation"]
    if set(eval_config) != {"solver", "steps", "max_examples"} or eval_config["solver"] not in {"euler", "heun"}:
        raise ValueError("Invalid evaluation solver configuration")
    if type(eval_config["steps"]) is not int or not 1 <= eval_config["steps"] <= 10000:
        raise ValueError("Invalid evaluation steps")
    if type(eval_config["max_examples"]) is not int or not 1 <= eval_config["max_examples"] <= 10000:
        raise ValueError("Invalid evaluation sample cap")
    return FlowArchitecture(**config["model"]), TrainingSettings(**config["training"]), eval_config


def run_trajectory_flow_pipeline(
    dataset: Path, config: Path, output: Path, *, resume_from: Path | None = None,
) -> dict:
    """Fit the model from the fused train split, then evaluate held-out groups."""
    architecture, settings, evaluation = read_configuration(config)
    prepared = run_training_preparation(
        dataset, seed=settings.seed, validation_fraction=settings.validation_fraction,
    )
    expected_guidance = {
        "nominal": {"side": 0, "speed_scale": 1.0, "obstacle_index": 0},
        "left": {"side": 1, "speed_scale": 1.0, "obstacle_index": 0},
        "right": {"side": -1, "speed_scale": 1.0, "obstacle_index": 0},
    }
    if prepared.guidance != expected_guidance:
        raise ValueError("Safe training requires nominal, left and right behavior guidance")
    with threadpool_limits(limits=settings.threads):
        trained = run_flow_training(
            prepared, architecture, settings, output, resume_from=resume_from,
        )
        model = trained.pop("model")
        population = len(prepared.validation)
        if population > evaluation["max_examples"]:
            indices = np.random.default_rng(settings.seed + 1000).choice(
                population, size=evaluation["max_examples"], replace=False,
            )
            sampled = tuple(prepared.validation[int(i)] for i in sorted(indices))
            evaluation_data = replace(prepared, validation=sampled)
        else:
            evaluation_data = prepared
        report = run_flow_evaluation(
            model, evaluation_data, seed=settings.seed + 1000,
            steps=evaluation["steps"], solver=evaluation["solver"],
            footprint_radius=prepared.footprint_radius,
        )
        report["validation_population"] = population
    write_json(output / "evaluation.json", report)
    return {
        "checkpoint": str(output / "weights.pt"),
        "sha256": trained["weights_sha256"],
        "best_validation_mse": trained["best_validation_mse"],
        "validation": report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path(".cache/safe-training-200k"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--output", type=Path, default=Path(".cache/trained-safe-flow"))
    parser.add_argument(
        "--resume-from", type=Path,
        help="Resume from this run's training-resume.pt checkpoint",
    )
    args = parser.parse_args(argv)
    print(json.dumps(run_trajectory_flow_pipeline(
        args.dataset, args.config, args.output, resume_from=args.resume_from,
    ), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
