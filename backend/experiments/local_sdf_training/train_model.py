"""Train the SDF-conditioned model using the established flow-matching trainer."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from backend.src.common.storage import read_toml_config
from backend.src.trajectory_flow.continuous_local_sdf import ContinuousSDFArchitecture
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    run_local_training_preparation,
)
from backend.src.trajectory_flow.train import TrainingSettings, run_flow_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("continuous_training.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    cfg = read_toml_config(args.config)
    if set(cfg) != {"model", "training"} or set(cfg["model"]) - {
            "width", "depth", "context_width", "knots", "boundary_mode"}:
        raise ValueError("Expected model capacity and training settings")
    _, data = read_local_metadata(args.dataset)
    if data.dataset.experiment_mode != "wide_detour":
        raise ValueError("Continuous training requires straight wide-detour data")
    model_options = {"knots": data.dataset.horizon - 3} | cfg["model"]
    architecture = ContinuousSDFArchitecture(horizon=data.dataset.horizon, dt=data.dataset.dt,
                                            grid=data.grid, **model_options)
    settings = TrainingSettings(**cfg["training"])
    if any((settings.focus_weight, settings.clearance_weight,
            settings.rollout_focus_weight, settings.rollout_clearance_weight)):
        raise ValueError("Legacy circle-only geometry losses do not apply to the unified SDF; disable geometry losses")
    if settings.dynamic_weight:
        raise ValueError("Continuous training requires flow matching without legacy dynamics loss")
    with threadpool_limits(limits=settings.threads):
        prepared = run_local_training_preparation(args.dataset)
        trained = run_flow_training(prepared, architecture, settings, args.output, resume_from=args.resume_from)
    trained.pop("model")
    print(json.dumps(trained, indent=2))


if __name__ == "__main__":
    main()
