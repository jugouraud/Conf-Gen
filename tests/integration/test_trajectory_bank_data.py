"""Frozen flow samples are labeled and stored on independent bank scenarios."""

import json
from pathlib import Path

import pytest

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.experiments.trajectory_flow.bank_data import run_bank_data
from backend.src.expert.pipeline import run_expert_pipeline
from backend.src.expert.storage import read_record
from backend.src.trajectory_flow.data import run_training_preparation
from backend.src.trajectory_flow.model import FlowArchitecture
from backend.src.trajectory_flow.train import TrainingSettings, run_flow_training

pytestmark = pytest.mark.integration
CONFIG = Path("backend/experiments/trajectory_flow/safe_training_200k.toml")


def test_frozen_model_bank_data_keeps_natural_and_stress_samples_separate(tmp_path):
    config, settings = read_configuration(CONFIG)
    scenes, source = run_scene_sampling(dict(settings, count=64), config)
    training_dataset = tmp_path / "training_scenarios"
    generated = run_expert_pipeline(config, scenes, training_dataset, scene_source=source)
    assert generated["status"] == "complete"
    prepared = run_training_preparation(training_dataset, seed=7, validation_fraction=0.2)
    checkpoint = tmp_path / "checkpoint"
    trained = run_flow_training(
        prepared,
        FlowArchitecture(
            prepared.horizon, prepared.dt, width=32, depth=1,
            context_width=16, knots=8, track=scenes[0]["track"],
        ),
        TrainingSettings(
            epochs=1, batch_size=8, patience=1, seed=7, threads=1,
            focus_weight=0.0, clearance_weight=0.0,
        ),
        checkpoint,
    )
    report = run_bank_data(
        CONFIG, tmp_path / "bank_scenarios", checkpoint,
        trained["weights_sha256"], tmp_path / "bank",
        scenario_seed=20261129, scenario_count=32, scene_count=4,
        seeds=(1, 2), probe_count=2, bank_size=1,
        steps=2, solver="euler", stress_steps=1,
    )
    assert report["scenes"] == 4
    assert sum(report["sample_counts"].values()) == 16
    assert report["scenario_dataset_id"] != generated["dataset_id"]
    assert (tmp_path / "bank" / "probes.npz").is_file()
    bank = read_record(tmp_path / "bank" / "bank.json")
    assert bank["representation"] == "trajectory_drift_effect"
    contexts = [json.loads(line) for line in (tmp_path / "bank" / "contexts.jsonl").read_text().splitlines()]
    samples = [json.loads(line) for line in (tmp_path / "bank" / "samples.jsonl").read_text().splitlines()]
    assert len(contexts) == 4 and len(samples) == 16
    assert all("probe_signature" in row for row in contexts)
    context_ids = {row["context_id"] for row in contexts}
    assert all(row["context_id"] in context_ids for row in samples)
    completed = [row for row in samples if row["label"] in {"safe", "unsafe"}]
    assert completed
    assert all("generated_trajectory" in row and "trajectory_drift_effect" in row
               for row in completed)
    assert all(row["sampling_policy"] == "nominal" for row in samples
               if row["sample_id"] in bank["safe_sample_ids"])
