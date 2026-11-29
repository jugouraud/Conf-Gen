"""Test-only cohort and joint detector contracts for the deferred 4x experiment."""

import json

import numpy as np
import pytest

from backend.experiments.trajectory_flow.paired_detection_repair import (
    _feature,
    _flag,
    _partition_rows,
    _sample_test_rows,
    _score,
    run_experiment,
)
from backend.src.common.storage import calculate_file_sha256
from backend.src.control.contracts import Context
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
