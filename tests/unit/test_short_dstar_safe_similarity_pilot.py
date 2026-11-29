"""Small cohort separation and one-class path scoring."""

import numpy as np
import pytest

from backend.experiments.trajectory_flow.paired_detection_repair import _flag
from backend.experiments.trajectory_flow.short_dstar_safe_similarity_pilot import (
    _bank_features,
    _feature,
    _pilot_partitions,
    _verified_pilot_shards,
    run_pilot,
)
from backend.src.common.storage import calculate_file_sha256, write_json
from backend.src.control.contracts import Context
from backend.src.mpc.geometry import Obstacle, minimum_clearance


def test_pilot_partitions_keep_source_groups_disjoint():
    rows = [
        {"dataset_id": "shard-1", "group_id": f"episode-{index}",
         "target_id": f"target-{index}"}
        for index in range(6)
    ]
    bank, calibration, evaluation = _pilot_partitions(rows, 1, 2, 3, 11)
    groups = [set(row["group_id"] for row in part)
              for part in (bank, calibration, evaluation)]
    assert tuple(map(len, groups)) == (1, 2, 3)
    assert set().union(*groups) == {row["group_id"] for row in rows}
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    with pytest.raises(ValueError, match="duplicate source groups"):
        _pilot_partitions(rows[:-1] + [dict(rows[0])], 1, 2, 3, 11)


def test_larger_pilot_plan_uses_all_test_groups_with_largest_reference_bank():
    rows = [{"dataset_id": "shard-1", "group_id": f"episode-{index}"}
            for index in range(10)]
    bank, calibration, evaluation = _pilot_partitions(rows, 5, 1, 4, 11)
    assert (len(bank), len(calibration), len(evaluation)) == (5, 1, 4)
    assert {row["group_id"] for part in (bank, calibration, evaluation)
            for row in part} == {row["group_id"] for row in rows}


def test_seed_source_scenes_are_reserved_to_reference_bank():
    rows = [{"dataset_id": "shard-1", "group_id": f"episode-{index}"}
            for index in range(10)]
    required = {"shard-1:episode-2", "shard-1:episode-7"}
    bank, calibration, evaluation = _pilot_partitions(rows, 5, 1, 4, 11, required)
    assert required <= {f"{row['dataset_id']}:{row['group_id']}" for row in bank}
    assert not required & {
        f"{row['dataset_id']}:{row['group_id']}"
        for row in calibration + evaluation
    }
    with pytest.raises(ValueError, match="do not fit"):
        _pilot_partitions(rows, 1, 1, 8, 11, required)


def test_joint_banks_keep_only_colliding_blind_paths_and_preserve_relative_features():
    original = Context("episode-1", 0, (0.0, 0.0), (1.0, 0.0),
                       (Obstacle(((0.0, 0.0), (1.0, 0.0)), 0.2),), 0.4, 1)
    translated = Context("episode-2", 0, (5.0, 0.0), (6.0, 0.0),
                         (Obstacle(((5.0, 0.0), (6.0, 0.0)), 0.2),), 0.4, 1)
    safe = np.array([[0.0, 0.5], [1.0, 0.5]])
    blind = np.array([[0.0, 0.0], [1.0, 0.0]])
    blind_clearance = minimum_clearance(blind, original.obstacles, 0.1)
    safe_feature, unsafe_feature = _bank_features(
        safe, blind, blind_clearance, original)
    assert blind_clearance < 0
    assert unsafe_feature is not None
    assert np.array_equal(safe_feature, _feature(safe, original))
    assert np.array_equal(unsafe_feature, _feature(blind, original))
    _, noncolliding_feature = _bank_features(
        safe, safe, minimum_clearance(safe, original.obstacles, 0.1), original)
    assert noncolliding_feature is None
    assert np.array_equal(_feature(safe, original),
                          _feature(safe + [5.0, 0.0], translated))


@pytest.mark.parametrize(("d_safe", "d_unsafe", "expected"), [
    (0.6, 0.8, True),   # too far from the safe bank only
    (0.2, 0.5, True),   # close to the unsafe bank at the cutoff
    (0.5, 0.8, False),  # safe cutoff is strict
])
def test_joint_detector_flags_either_distance_condition(d_safe, d_unsafe, expected):
    assert _flag(d_safe, d_unsafe, r_safe=0.5, r_unsafe=0.5) is expected


@pytest.mark.parametrize("cap", (0, 1, float("nan"), True, "0.05"))
def test_pilot_rejects_invalid_unsafe_fpr_cap_before_reading_inputs(tmp_path, cap):
    with pytest.raises(ValueError, match="unsafe_fpr_cap"):
        run_pilot(tmp_path / "dataset", tmp_path / "checkpoint", tmp_path / "output",
                  bank_count=1, calibration_count=1, evaluation_count=1,
                  shard_count=1, unsafe_fpr_cap=cap)


def test_small_shard_subset_requires_checkpoint_provenance(tmp_path):
    provenance = []
    for index in (1, 2):
        root = tmp_path / f"batch-{index:03d}"
        write_json(root / "status.json", {"state": "complete", "dataset_id": f"dataset-{index}"})
        write_json(root / "frozen.json", {"source": index})
        provenance.append({"dataset_id": f"dataset-{index}",
                           "manifest_sha256": calculate_file_sha256(root / "frozen.json")})
    metadata = {"dataset_provenance": provenance}
    (tmp_path / "batch-001.zip").write_bytes(b"archived copy")
    assert len(_verified_pilot_shards(tmp_path, metadata, 2)) == 2
    write_json(tmp_path / "batch-002/frozen.json", {"source": "modified"})
    with pytest.raises(ValueError, match="differs from checkpoint"):
        _verified_pilot_shards(tmp_path, metadata, 2)
