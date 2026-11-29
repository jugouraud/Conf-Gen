"""Read-only paired-browser artifact and drawing contracts."""

import pytest

from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.scenes import Scene, TimedObstacle
from backend.src.expert.storage import digest, publish_jsonl, publish_record
from backend.src.expert.track import TrackSpec
from frontend import paired_browser

pytestmark = pytest.mark.unit


def _row(index: int) -> dict:
    scene = Scene(
        scene_id=f"scene-{index:06d}", group_id=f"episode-{index:06d}",
        map_id="fixed-ellipse-v3", bounds=(-6.5, 6.5, -5.0, 5.0),
        start_time=0.0, initial_state=(5.0, 0.0), initial_velocity=(0.0, 0.0),
        goal=(4.8, 0.8), obstacles=(TimedObstacle(
            "obstacle-0", [0.0, 0.4, 0.8], [[5.3, 0.4]] * 3, 0.16,
        ),), track=TrackSpec(),
    )
    path = [[5.0, 0.0], [5.0, 0.4], [4.8, 0.8]]
    return {
        "scene_id": scene.scene_id, "group_id": scene.group_id,
        "observation": scene.to_record(), "guidance": {"name": "nominal"},
        "sampling_policy": "adaptive_nominal",
        "valid": {
            "label": "safe", "seed": index * 2, "generated_trajectory": path,
            "safety_score": 0.2, "minimum_obstacle_clearance_m": None,
            "minimum_track_clearance_m": 0.2,
        },
        "failed": {
            "label": "unsafe", "seed": index * 2 + 1,
            "generated_trajectory": path,
            "safety_score": -0.1, "minimum_obstacle_clearance_m": None,
            "minimum_track_clearance_m": -0.1,
        },
    }


def test_reads_verified_completed_pairs_and_draws_both_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(paired_browser, "PAIR_LIMIT", 2)
    plan = {
        "schema": "challenging-paired-plan-v1",
        "config_sha256": calculate_file_sha256(paired_browser.CHALLENGE_CONFIG),
    }
    publish_record(tmp_path / "plan.json", plan)
    batch = tmp_path / "batches" / "batch-0001"
    publish_jsonl(batch / "pairs.jsonl", [_row(0), _row(1)])
    publish_record(batch / "summary.json", {
        "schema": "challenging-paired-batch-v1", "plan_sha256": digest(plan),
        "pairs_sha256": calculate_file_sha256(batch / "pairs.jsonl"),
    })

    pairs = paired_browser.read_first_pairs(tmp_path)
    assert [pair.scene.scene_id for pair in pairs] == ["scene-000000", "scene-000001"]
    assert pairs[0].valid.seed != pairs[0].failed.seed
    svg = paired_browser.render_pair_svg(pairs[0])
    assert svg.count("<polyline") == 2
    assert 'stroke-dasharray="0.16 0.10"' in svg
    assert 'data-kind="clearance"' in svg
    assert 'r="0.430"' in svg  # 0.16 obstacle + 0.15 footprint + 0.12 clearance.
    assert 'role="img"' in svg

    publish_record(tmp_path / "plan.json", dict(plan, config_sha256="changed"))
    with pytest.raises(ValueError, match="configuration differs"):
        paired_browser.read_first_pairs(tmp_path)
    publish_record(tmp_path / "plan.json", plan)
    (batch / "pairs.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="receipt"):
        paired_browser.read_first_pairs(tmp_path)


def test_rejects_incorrect_pair_labels_and_shared_seed():
    row = _row(3)
    row["failed"]["label"] = "safe"
    with pytest.raises(ValueError, match="physical label"):
        paired_browser._paired_scene(row, 0.27)
    row["failed"]["label"] = "unsafe"
    row["failed"]["seed"] = row["valid"]["seed"]
    with pytest.raises(ValueError, match="distinct seeds"):
        paired_browser._paired_scene(row, 0.27)
