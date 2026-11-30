"""Test-only cohort and joint detector contracts for the deferred 4x experiment."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.expert_trajectories.scenes import run_scene_sampling
from backend.experiments.trajectory_flow import paired_detection_repair as repair
from backend.experiments.trajectory_flow.anchor_data import physical_fingerprint
from backend.experiments.trajectory_flow.paired_detection_repair import (
    _feature,
    _flag,
    _partition_rows,
    _sample_test_rows,
    _score,
    run_anchor_repair,
    run_experiment,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Context
from backend.src.expert.storage import publish_jsonl, publish_record, read_record
from backend.src.expert.track import TrackSpec
from backend.src.mpc.geometry import Obstacle


def test_test_only_sampling_verifies_checkpoint_and_uses_all_selected_groups(tmp_path):
    path = tmp_path / "dataset.jsonl"
    with path.open("w", encoding="utf-8") as stream:
        for index in range(30):
            row = {
                "schema": "expert-target-v1", "dataset_id": "aware-dataset",
                "split": "test", "group_id": f"episode-{index}",
                "target_id": f"target-{index}",
                "usage": "reserved_expert_label_not_conformal_score",
                "validation": {"valid": True},
                "augmentation": {"variant": "original", "source_target_id": f"target-{index}"},
            }
            stream.write(json.dumps(row) + "\n")
            stream.write(json.dumps(dict(row, augmentation={"variant": "mirror"})) + "\n")
    metadata = {
        "dataset_id": "aware-dataset",
        "expert_manifest_sha256": calculate_file_sha256(path),
    }
    selected, total = _sample_test_rows(path, metadata, 10, 17)
    again, repeated_total = _sample_test_rows(path, metadata, 10, 17)
    trusted, trusted_total = _sample_test_rows(path, metadata, 10, 17, trusted=True)
    assert total == repeated_total == 30
    assert trusted_total == total
    assert [row["target_id"] for row in trusted] == [row["target_id"] for row in selected]
    assert [row["target_id"] for row in selected] == [row["target_id"] for row in again]
    bank, calibration, evaluation = _partition_rows(selected, 17)
    assert (len(bank), len(calibration), len(evaluation)) == (5, 1, 4)
    assert {row["target_id"] for part in (bank, calibration, evaluation)
            for row in part} == {row["target_id"] for row in selected}
    with pytest.raises(ValueError, match="differs from the checkpoint"):
        _sample_test_rows(path, dict(metadata, expert_manifest_sha256="0" * 64), 10, 17)
    with pytest.raises(ValueError, match="Requested 31 test groups"):
        _sample_test_rows(path, metadata, 31, 17)


def test_test_group_sample_rejects_duplicate_originals(tmp_path):
    path = tmp_path / "dataset.jsonl"
    row = {
        "schema": "expert-target-v1", "dataset_id": "aware-dataset",
        "split": "test", "group_id": "episode-1", "target_id": "target-1",
        "usage": "reserved_expert_label_not_conformal_score",
        "validation": {"valid": True},
        "augmentation": {"variant": "original", "source_target_id": "target-1"},
    }
    path.write_text(2 * (json.dumps(row) + "\n"), encoding="utf-8")
    metadata = {"dataset_id": "aware-dataset",
                "expert_manifest_sha256": calculate_file_sha256(path)}
    with pytest.raises(ValueError, match="duplicate original test group"):
        _sample_test_rows(path, metadata, 1, 17)


def test_trusted_sampling_skips_noncandidate_rows_and_source_checksum(tmp_path):
    path = tmp_path / "dataset.jsonl"
    with path.open("wb") as stream:
        stream.write(b"unparsed generator-owned row\n")
        for index in range(12):
            row = {
                "augmentation": {"variant": "original", "source_target_id": f"target-{index}"},
                "group_id": f"episode-{index}", "split": "test", "target_id": f"target-{index}",
            }
            stream.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())
            row["augmentation"]["variant"] = "mirror"
            stream.write((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())
    metadata = {"dataset_id": "aware-dataset", "expert_manifest_sha256": "0" * 64}
    selected, total = _sample_test_rows(path, metadata, 10, 17, trusted=True)
    assert total == 12
    assert len(selected) == 10
    assert {row["augmentation"]["variant"] for row in selected} == {"original"}


@pytest.mark.parametrize("count", (0, 199, 50_001, True))
def test_experiment_rejects_unbounded_sample_counts_before_reading_inputs(tmp_path, count):
    with pytest.raises(ValueError, match="bounded experiment settings"):
        run_experiment(tmp_path / "aware", tmp_path / "checkpoint", tmp_path / "output",
                       test_groups=count)


def test_detector_risk_orders_colliding_like_path_above_safe_like_path():
    safe_bank = np.array([[1.0, 1.0]])
    unsafe_bank = np.array([[0.0, 0.0]])
    safe_distances = _score(np.array([1.0, 1.0]), safe_bank, unsafe_bank)
    unsafe_distances = _score(np.array([0.0, 0.0]), safe_bank, unsafe_bank)
    assert safe_distances[0] - safe_distances[1] < unsafe_distances[0] - unsafe_distances[1]
    assert not _flag(*safe_distances, 0.5, 0.5)
    assert _flag(*unsafe_distances, 0.5, 0.5)


def test_trajectory_feature_uses_path_relative_to_moving_obstacle():
    context = Context("episode", 0, (0.0, 0.0), (1.0, 0.0),
                      (Obstacle(((0.0, 0.0), (1.0, 0.0)), 0.2),), 0.4, 1)
    translated = Context("other", 0, (5.0, 0.0), (6.0, 0.0),
                         (Obstacle(((5.0, 0.0), (6.0, 0.0)), 0.2),), 0.4, 1)
    path = np.array([[0.0, 0.5], [1.0, 0.5]])
    assert np.array_equal(_feature(path, context),
                          _feature(path + [5.0, 0.0], translated))
    assert not np.array_equal(_feature(path, context),
                              _feature(path + [0.0, 0.3], context))


def test_anchor_repair_consumes_completed_decisions_and_rejects_changed_flags(tmp_path, monkeypatch):
    config_path = Path(repair.__file__).with_name("safe_training_200k.toml")
    config, settings = read_configuration(config_path)
    observations, _ = run_scene_sampling(dict(settings, count=4), config)
    suite, comparison, checkpoint = (tmp_path / name for name in ("suite", "comparison", "checkpoint"))
    (suite / "final_test").mkdir(parents=True)
    (comparison / "final_test").mkdir(parents=True)
    (comparison / "pair_mean").mkdir()
    checkpoint.mkdir()
    sha = "a" * 64
    publish_record(checkpoint / "metadata.json", {"weights_sha256": sha})
    scenes, samples, decisions = [], [], []
    for index, (observation, label, flagged) in enumerate(zip(
            observations[:2], ("unsafe", "safe"), (True, False), strict=True)):
        scenario_id = f"final_test:{observation['scene_id']}"
        group_id = f"final_test:{observation['group_id']}"
        fingerprint = physical_fingerprint(observation, "nominal")
        scenes.append({"scenario_id": scenario_id, "group_id": group_id,
                       "guidance": "nominal", "observation": observation,
                       "physical_fingerprint": fingerprint})
        samples.append({"scenario_id": scenario_id, "group_id": group_id,
                        "guidance": "nominal", "physical_fingerprint": fingerprint,
                        "seed": index + 11, "label": label,
                        "validation": {"valid": label == "safe"},
                        "generated_trajectory": np.full((config.planner.horizon + 1, 2), index)})
        decisions.append({"scenario_id": scenario_id, "label": label,
                          "d_safe": 2.0 if flagged else 0.0, "d_unsafe": 2.0,
                          "safe_flag": flagged, "unsafe_flag": False, "flagged": flagged})
    scenes_path = suite / "final_test" / "scenes.jsonl"
    samples_path = comparison / "final_test" / "samples.jsonl"
    decisions_path = comparison / "pair_mean" / "test_decisions.jsonl"
    publish_jsonl(scenes_path, scenes)
    publish_jsonl(samples_path, samples)
    publish_jsonl(decisions_path, decisions)
    scene_sha = calculate_file_sha256(scenes_path)
    publish_record(suite / "summary.json", {
        "schema": "trajectory-flow-scenario-suite-v1",
        "cross_role_duplicate_physical_scenarios": 0,
        "artifacts": {"final_test": scene_sha},
        "roles": {"final_test": {"validated_scenarios": 2}},
    })
    publish_record(comparison / "status.json", {"status": "complete"})
    publish_record(comparison / "experiment.json", {
        "schema": "trajectory-anchor-comparison-v1",
        "config": {"suite": str(suite), "config": str(config_path),
                   "checkpoint": str(checkpoint), "sha256": sha, "seed": 9},
    })
    publish_record(comparison / "reference.json", {
        "schema": "trajectory-adaptive-reference-v1", "feature": "trajectory_signature",
        "checkpoint_sha256": sha,
        "checkpoint_metadata_sha256": calculate_file_sha256(checkpoint / "metadata.json"),
        "config_sha256": calculate_file_sha256(config_path),
        "suite_summary_sha256": calculate_file_sha256(suite / "summary.json"),
        "solver": "heun", "steps": 32, "model_revision": "test-model",
    })
    publish_record(comparison / "final_test" / "sampling.json", {
        "count": 2, "role": "final_test", "feature": "trajectory_signature",
        "solver": "heun", "steps": 32, "scenes_sha256": scene_sha,
        "samples_sha256": calculate_file_sha256(samples_path),
    })
    publish_record(comparison / "pair_mean" / "calibration.json", {"r_safe": 1.0, "r_unsafe": 1.0})
    publish_record(comparison / "calibration.json", {"pair_mean": {"r_safe": 1.0, "r_unsafe": 1.0}})
    model = SimpleNamespace(revision="test-model", architecture=SimpleNamespace(
        track=asdict(TrackSpec(**settings["track"])),
        horizon=config.planner.horizon, dt=config.planner.dt),
        guidance={g.name: {"side": g.side, "speed_scale": g.speed_scale,
                           "obstacle_index": g.obstacle_index} for g in config.guidance},
        assert_frozen=lambda: None)
    monkeypatch.setattr(repair, "load_flow_checkpoint", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(repair, "run_flow_sampling", lambda *_args, **_kwargs: SimpleNamespace(
        reference=np.ones((config.planner.horizon + 1, 2))))

    def physical(_scene, _guidance, _config, path):
        valid = bool(np.asarray(path)[0, 0] >= 0.5)
        return {"label": "safe" if valid else "unsafe", "validation": {"valid": valid},
                "safety_score": 1.0 if valid else -1.0,
                "minimum_obstacle_clearance_m": None, "minimum_track_clearance_m": 1.0}

    monkeypatch.setattr(repair, "label_generated_reference", physical)
    output = tmp_path / "repair"
    report = run_anchor_repair(comparison, checkpoint, output, trusted_sha256=sha,
                               configuration="pair_mean", repair_seed=99)
    assert report["counts"] == {"repaired": 1, "not_flagged": 1,
                                "before_unsafe": 1, "after_safe": 2, "before_safe": 1,
                                "flagged_before_unsafe": 1, "flagged_after_safe": 1}
    rows = [json.loads(line) for line in (output / "trajectories.jsonl").read_text().splitlines()]
    assert [row["repair_status"] for row in rows] == ["repaired", "not_flagged"]
    assert all(row["after_label"] == "safe" for row in rows)
    assert read_record(output / "summary.json")["trajectories_sha256"] == calculate_file_sha256(
        output / "trajectories.jsonl")

    monkeypatch.setattr(repair, "run_flow_sampling", lambda *_args, **_kwargs: SimpleNamespace(
        reference=np.zeros((config.planner.horizon + 1, 2))))
    unsafe_candidate = run_anchor_repair(comparison, checkpoint, tmp_path / "unsafe-candidate",
                                         trusted_sha256=sha, configuration="pair_mean", repair_seed=99)
    assert unsafe_candidate["counts"]["candidate_unsafe"] == 1
    assert unsafe_candidate["counts"]["after_unsafe"] == 1

    def failed_sample(*_args, **_kwargs):
        raise ValueError("nonfinite sample")

    monkeypatch.setattr(repair, "run_flow_sampling", failed_sample)
    failed_candidate = run_anchor_repair(comparison, checkpoint, tmp_path / "failed-candidate",
                                         trusted_sha256=sha, configuration="pair_mean", repair_seed=99)
    assert failed_candidate["counts"]["repair_failed"] == 1
    assert failed_candidate["counts"]["after_unsafe"] == 1

    decisions[0]["safe_flag"] = False
    publish_jsonl(decisions_path, decisions)
    with pytest.raises(ValueError, match="frozen calibration"):
        run_anchor_repair(comparison, checkpoint, tmp_path / "invalid-repair", trusted_sha256=sha,
                          configuration="pair_mean", repair_seed=99)
    assert not (tmp_path / "invalid-repair").exists()

    publish_record(comparison / "status.json", {"status": "running"})
    with pytest.raises(ValueError, match="must be complete"):
        run_anchor_repair(comparison, checkpoint, tmp_path / "incomplete-repair", trusted_sha256=sha,
                          configuration="pair_mean", repair_seed=99)
