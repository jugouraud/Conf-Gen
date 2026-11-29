"""Real expert JSONL -> learned weights -> frozen adapter -> sampled reference."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from backend.experiments.trajectory_flow.pipeline import run_trajectory_flow_pipeline
from backend.experiments.trajectory_flow.training_data import run_training_data
from backend.src.control.model import TorchTrajectoryAdapter
from backend.src.trajectory_flow.data import run_training_preparation
from backend.src.trajectory_flow.model import FlowArchitecture
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import (
    TrainingSettings,
    load_flow_checkpoint,
    run_flow_training,
)

pytestmark = pytest.mark.integration


def test_train_on_checked_in_expert_targets_and_reload_checkpoint(tmp_path):
    root = Path(__file__).resolve().parents[2]
    dataset = root / "backend/experiments/expert_trajectories/example_dataset"
    prepared = run_training_preparation(dataset, seed=13, validation_fraction=0.2)
    assert len(prepared.fit) >= 2
    assert len(prepared.validation) >= 1
    assert not set(prepared.fit_groups) & set(prepared.validation_groups)
    settings = TrainingSettings(
        epochs=3, batch_size=4, patience=3, seed=13, threads=1,
        focus_weight=1.0, clearance_weight=0.5,
    )
    trained = run_flow_training(
        prepared,
        FlowArchitecture(prepared.horizon, prepared.dt, width=32, depth=1, context_width=16),
        settings,
        tmp_path / "flow_run",
    )
    checkpoint = tmp_path / "flow_run"
    assert (checkpoint / "weights.pt").is_file()
    assert (checkpoint / "metadata.json").is_file()
    assert trained["best_validation_objective"] >= 0
    history = json.loads((checkpoint / "history.json").read_text())
    assert all("validation_focus_m2" in row and "validation_clearance_m2" in row
               for row in history)
    loaded = load_flow_checkpoint(checkpoint, expected_sha256=trained["weights_sha256"])
    sample = run_flow_sampling(
        loaded, prepared.validation[0].context, prepared.validation[0].guidance,
        seed=77, steps=4, solver="euler",
    )
    assert sample.reference.shape == (prepared.horizon + 1, 2)
    assert np.isfinite(sample.reference).all()
    adapter = TorchTrajectoryAdapter(loaded, loaded.revision)
    probe = np.zeros(2 * (prepared.horizon + 1))
    current = prepared.validation[0]
    signature = adapter.drift(probe, 0.5, current.context, current.guidance) - adapter.baseline(probe, 0.5)
    assert signature.shape == probe.shape
    assert np.isfinite(signature).all()
    with pytest.raises(ValueError, match="identity mismatch"):
        load_flow_checkpoint(checkpoint, expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="frozen"):
        loaded.train()
        loaded.assert_frozen()


def test_new_safe_dataset_trains_one_frozen_model(tmp_path):
    root = Path(__file__).resolve().parents[2]
    preset = root / "backend/experiments/trajectory_flow/safe_training_200k.toml"
    generation_config = tmp_path / "small-safe.toml"
    generation_config.write_text(preset.read_text().replace("count = 200000", "count = 32"))
    run_training_data(
        generation_config, tmp_path / "shards", tmp_path / "dataset",
        batch_scenes=16, workers=1, resume=False,
    )
    training_config = tmp_path / "small-model.toml"
    config = (root / "backend/experiments/trajectory_flow/config.toml").read_text()
    for old, new in (
        ("width = 256", "width = 32"), ("depth = 4", "depth = 1"),
        ("context_width = 64", "context_width = 16"), ("knots = 48", "knots = 8"),
        ("epochs = 200", "epochs = 1"), ("batch_size = 16", "batch_size = 4"),
        ("patience = 35", "patience = 1"), ("threads = 2", "threads = 1"),
        ("focus_weight = 10", "focus_weight = 0"),
        ("clearance_weight = 2", "clearance_weight = 0"),
        ("steps = 32", "steps = 2"), ("max_examples = 512", "max_examples = 4"),
    ):
        config = config.replace(old, new)
    training_config.write_text(config)
    report = run_trajectory_flow_pipeline(
        tmp_path / "dataset", training_config, tmp_path / "model",
    )
    metadata = json.loads((tmp_path / "model" / "metadata.json").read_text())
    assert metadata["dataset_id"] == json.loads(
        (tmp_path / "dataset" / "summary.json").read_text()
    )["dataset_id"]
    assert set(metadata["fit_groups"]).isdisjoint(metadata["validation_groups"])
    assert set(metadata["guidance"]) == {"nominal", "left", "right"}
    assert report["validation"]["examples"] <= 4
    assert report["validation"]["validation_population"] >= report["validation"]["examples"]
    load_flow_checkpoint(tmp_path / "model", expected_sha256=report["sha256"]).assert_frozen()


@pytest.mark.parametrize("change", ["split", "validation"])
def test_training_rejects_nontraining_or_unsafe_rows(tmp_path, change):
    source = Path(__file__).resolve().parents[2] / "backend/experiments/expert_trajectories/example_dataset"
    (tmp_path / "splits").mkdir()
    for name in (
        "status.json", "summary.json", "frozen.json", "normalization.json",
        "splits/train.jsonl",
    ):
        shutil.copy2(source / name, tmp_path / name)
    rows = [json.loads(line) for line in (tmp_path / "splits/train.jsonl").read_text().splitlines()]
    if change == "split":
        rows[0]["split"] = "test"
    else:
        rows[0]["validation"]["valid"] = False
    (tmp_path / "splits/train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    with pytest.raises(ValueError, match="non-training or unsafe"):
        run_training_preparation(tmp_path, seed=13, validation_fraction=0.2)
