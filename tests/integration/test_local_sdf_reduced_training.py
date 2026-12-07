"""Reduced-model training and weight-only checkpoint round trip."""

import json
from dataclasses import replace

import numpy as np
import torch

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_training.audit_representation import run_representation_audit
from backend.src.trajectory_flow.dynamic_loss import DynamicLoss
from backend.src.trajectory_flow.format_local_dataset import run_local_dataset_generation
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.local_sdf_model import SDFArchitecture
from backend.src.trajectory_flow.read_local_dataset import run_local_training_preparation
from backend.src.trajectory_flow.train import TrainingSettings, load_flow_checkpoint, run_flow_training


def test_reduced_training_and_checkpoint_round_trip(tmp_path):
    cfg = LocalDatasetConfig()
    cfg = replace(cfg, dataset=replace(cfg.dataset, train_groups_per_scenario=1,
                                       validation_groups_per_scenario=1, test_groups_per_scenario=1))
    dataset = tmp_path / "data"
    run_local_dataset_generation(cfg, dataset)
    audit = run_representation_audit(dataset, [8, 12, 31], 2)
    assert {row["split"] for row in audit["records"]} == {"train", "validation"}
    assert audit["summary"]["31"]["validation"]["max_position_error_m"] < 1e-8
    prepared = run_local_training_preparation(dataset)
    arch = SDFArchitecture(horizon=32, dt=.25, knots=12, grid=cfg.grid,
                           width=32, depth=1, context_width=16)
    safety = SafetySettings()
    dynamics = DynamicLoss(cfg, device=torch.device("cpu"), velocity_tolerance=safety.velocity_tolerance,
                           steering_tolerance=safety.steering_tolerance)
    settings = TrainingSettings(epochs=2, batch_size=8, threads=1, dynamic_weight=.01,
                                dynamic_start_epoch=1, dynamic_warmup_epochs=1,
                                dynamic_objective="derivative_matching")
    output = tmp_path / "model"
    result = run_flow_training(prepared, arch, settings, output, dynamics=dynamics)
    history = json.loads((output / "history.json").read_text())
    assert [h["dynamic_weight_effective"] for h in history] == [0., .01]
    assert history[0]["train_dynamic_loss"] == 0.
    assert history[1]["train_dynamic_jerk_matching"] > 0.
    model = load_flow_checkpoint(output, expected_sha256=result["weights_sha256"])
    row = prepared.validation[0]
    x = model.initialize(row.context, np.random.default_rng(101), None)
    assert x.shape == (28,) and model.drift(x, .5, row.context, "nominal").shape == x.shape
    path = model.decode(x).cpu().numpy()
    assert path.shape == (33, 2)
    np.testing.assert_allclose(path[[0, -1]], row.target[[0, -1]], atol=1e-6)
