"""Exercise the actual trained checkpoint/reader/sampler boundary in a full checkout."""

import json
from dataclasses import replace

import numpy as np
import pytest

from backend.experiments.local_sdf_safety.generate_dataset import main
from backend.experiments.local_sdf_safety.read_safety_dataset import iter_cohort, read_metadata, restore_condition, run_dataset_audit
from backend.src.common.storage import calculate_file_sha256
from backend.src.trajectory_flow.format_local_dataset import run_local_dataset_generation
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.local_sdf_model import SDFArchitecture
from backend.src.trajectory_flow.read_local_dataset import read_scene_manifest, run_local_training_preparation
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import TrainingSettings, load_flow_checkpoint, run_flow_training

pytestmark = pytest.mark.integration


def test_frozen_model_generations_replay_without_changes_to_checkpoint(tmp_path):
    config = LocalDatasetConfig()
    config = replace(config, dataset=replace(config.dataset, train_groups_per_scenario=1,
                                             validation_groups_per_scenario=1, test_groups_per_scenario=1))
    training = tmp_path / "nominal"
    run_local_dataset_generation(config, training)
    prepared = run_local_training_preparation(training)
    architecture = SDFArchitecture(horizon=config.dataset.horizon, dt=config.dataset.dt,
                                   knots=config.dataset.horizon-1, grid=config.grid,
                                   width=32, depth=1, context_width=16)
    checkpoint = tmp_path / "model"
    trained = run_flow_training(prepared, architecture, TrainingSettings(epochs=1, batch_size=8, threads=1), checkpoint)
    digest = trained["weights_sha256"]
    metadata_digest = calculate_file_sha256(checkpoint / "metadata.json")
    settings = tmp_path / "safety.toml"
    settings.write_text("\n".join(("reference_pairs = 1", "paired_test_pairs = 1", "calibration_scenes = 2",
                                  "generalization_scenes = 2", "seeds_per_scene = 2", "pair_attempts_per_target = 1",
                                  "candidate_budget = 3", "max_total_candidates = 14", "coarse_directions = 1", "refinement_rounds = 0",
                                  "steps = 2", "threads = 1")), encoding="utf-8")
    output = tmp_path / "safety"
    code = main(["--training-dataset", str(training), "--checkpoint", str(checkpoint), "--sha256", digest,
                 "--config", str(settings), "--output", str(output)])
    assert code in (0, 2)  # a one-epoch model need not yield any compatible pairs
    meta, frozen_config = read_metadata(output, allow_incomplete=True)
    assert meta["model"]["weights_sha256"] == digest
    assert meta["status"] == ("complete" if code == 0 else "insufficient_pair_yield")
    forbidden = {r["geometry_id"] for r in read_scene_manifest(training, config)}
    counts = run_dataset_audit(output, forbidden, allow_incomplete=True)
    assert counts["calibration"] == counts["generalization_test"] == 2
    model = load_flow_checkpoint(checkpoint, expected_sha256=digest)
    for row in iter_cohort(output, "calibration"):
        context = restore_condition(row["context"], frozen_config)
        for generation in (row["primary"], *row["seed_replicates"]):
            original = run_flow_sampling(model, context, "nominal", seed=generation["seed"], steps=2, solver="heun")
            np.testing.assert_array_equal(original.reference, generation["trajectory"])
    assert calculate_file_sha256(checkpoint / "weights.pt") == digest
    assert calculate_file_sha256(checkpoint / "metadata.json") == metadata_digest
    # The selected dataset is tied to the exact supplied nominal artifact.
    assert meta["model"]["nominal_manifest_sha256"] == json.loads((training / "metadata.json").read_text())["manifest_sha256"]
