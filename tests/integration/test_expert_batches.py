"""Generation-only shards exercise real subprocess, artifact, and resume boundaries."""

import subprocess
from pathlib import Path

import pytest

from backend.experiments.expert_trajectories.pipeline import run_batched_generation
from backend.experiments.trajectory_flow.training_data import run_training_data
from backend.src.expert.audit import run_dataset_validation
from backend.src.expert.storage import read_record

SAFE_PRESET = Path("backend/experiments/trajectory_flow/safe_training_200k.toml")
PRESET = SAFE_PRESET


def test_safe_training_data_fuses_scenario_split_shards(tmp_path):
    config = tmp_path / "safe.toml"
    config.write_text(SAFE_PRESET.read_text().replace("count = 200000", "count = 16"))
    report = run_training_data(
        config, tmp_path / "shards", tmp_path / "fused",
        batch_scenes=8, workers=1, resume=False,
    )
    manifest = read_record(tmp_path / "fused" / "frozen.json")
    assert report["scenes"] == 16
    assert report["validated_targets"] <= 16
    assert report["safety_counts"]["unsafe"] == 0
    assert len(manifest["group_splits"]) == 16
    assert len({row["group_id"] for row in manifest["scenes"]}) == 16
    assert all("guidance_index" in row for row in manifest["scenes"])
    assert sum(report["split_targets"].values()) == report["validated_targets"]
    resumed = run_training_data(
        config, tmp_path / "shards", tmp_path / "fused",
        batch_scenes=8, workers=1, resume=True,
    )
    assert resumed == report


def test_generation_batches_are_disjoint_valid_and_resumable(tmp_path, monkeypatch):
    config = tmp_path / "small.toml"
    config.write_text(PRESET.read_text().replace("count = 200000", "count = 8"))
    output = tmp_path / "generated"
    run_child = subprocess.run

    def interrupt_second_batch(command, *, check):
        if "batch-002" in command[command.index("--output") + 1]:
            raise subprocess.CalledProcessError(1, command)
        return run_child(command, check=check)

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", interrupt_second_batch)
        with pytest.raises(subprocess.CalledProcessError):
            run_batched_generation(config, output, batch_scenes=4)
    assert not (output / "batch-002").exists()
    run_batched_generation(config, output, batch_scenes=4, resume=True)
    batches = sorted(output.glob("batch-*"))
    assert len(batches) == 2
    scenes = []
    receipts = {}
    for batch in batches:
        assert run_dataset_validation(batch)["valid"]
        manifest = read_record(batch / "frozen.json")
        scenes.extend(manifest["scenes"])
        receipts.update({p: p.read_bytes() for p in (batch / "attempts").glob("*.json")})
    assert [scene["index"] for scene in scenes] == list(range(8))
    assert len({scene["scene_id"] for scene in scenes}) == 8
    assert len({tuple(scene["raw_observation"]["initial_state"]) for scene in scenes}) == 8
    run_batched_generation(config, output, batch_scenes=4, resume=True)
    assert all(path.read_bytes() == content for path, content in receipts.items())
    with pytest.raises(ValueError, match="batch plan"):
        run_batched_generation(config, output, batch_scenes=8, resume=True)
    config.write_text(config.read_text().replace("seed = 20261128", "seed = 42"))
    with pytest.raises(ValueError, match="batch plan"):
        run_batched_generation(config, output, batch_scenes=4, resume=True)
    assert not list(output.rglob("*.pt"))


@pytest.mark.parametrize("count,batch", [(8, 3), (9, 4), (200001, 1000)])
def test_invalid_batch_bounds_fail_before_output(tmp_path, count, batch):
    config = tmp_path / "small.toml"
    config.write_text(PRESET.read_text().replace("count = 200000", f"count = {count}"))
    output = tmp_path / "generated"
    with pytest.raises(ValueError):
        run_batched_generation(config, output, batch_scenes=batch)
    assert not output.exists()


def test_failed_child_stops_generation(tmp_path, monkeypatch):
    calls = []

    def fail(command, *, check):
        calls.append(command)
        assert check
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        run_batched_generation(PRESET, tmp_path / "generated")
    assert len(calls) == 1
