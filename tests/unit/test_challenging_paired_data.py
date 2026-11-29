"""Bounded adaptive pairing and hard-scene configuration without generation."""

import json
from types import SimpleNamespace

import pytest

from backend.experiments.expert_trajectories.pipeline import read_configuration
from backend.experiments.trajectory_flow import challenging_paired_data as paired
from backend.src.common.storage import calculate_file_sha256
from backend.src.expert.config import Guidance

pytestmark = pytest.mark.unit


def test_hard_scene_distribution_preserves_physical_contract():
    base, base_scenes = read_configuration(paired.TRAINING_CONFIG)
    hard, hard_scenes = read_configuration(paired.DEFAULT_CONFIG)
    assert hard.vehicle == base.vehicle
    assert hard_scenes["track"] == base_scenes["track"]
    assert hard_scenes["obstacle_radius_range"] == base_scenes["obstacle_radius_range"]
    assert hard_scenes["training_guidance_weights"] == [0.1, 0.45, 0.45]
    assert hard_scenes["goal_arc_range"][0] > base_scenes["goal_arc_range"][0]
    assert max(map(abs, hard_scenes["obstacle_lateral_range"])) < max(
        map(abs, base_scenes["obstacle_lateral_range"])
    )


def test_seed_search_stops_on_second_label_and_uses_distinct_random_seeds(monkeypatch):
    seen = []

    def sample(*args, seed, **kwargs):
        seen.append(seed)
        return SimpleNamespace(reference=seed)

    labels = iter(("unsafe", "unsafe", "safe"))
    monkeypatch.setattr(paired, "run_flow_sampling", sample)
    monkeypatch.setattr(
        paired, "label_generated_reference",
        lambda *args: {"label": next(labels)},
    )
    result, counts = paired._search_pair(
        object(), object(), object(), Guidance("left", side=1), object(),
        scene_index=7, base_seed=20261211, max_seeds=8, steps=32, solver="heun",
    )
    assert counts == {"unsafe": 2, "safe": 1}
    assert len(seen) == len(set(seen)) == 3
    assert result["valid"]["seed"] == seen[2]
    assert result["failed"]["seed"] == seen[0]
    assert seen == list(paired._seed_stream(20261211, 7, 3))


def test_seed_search_reports_unpaired_scene_after_budget(monkeypatch):
    monkeypatch.setattr(
        paired, "run_flow_sampling",
        lambda *args, **kwargs: SimpleNamespace(reference=0),
    )
    monkeypatch.setattr(
        paired, "label_generated_reference",
        lambda *args: {"label": "safe"},
    )
    result, counts = paired._search_pair(
        object(), object(), object(), Guidance("left", side=1), object(),
        scene_index=9, base_seed=20261211, max_seeds=4, steps=32, solver="heun",
    )
    assert result is None
    assert counts == {"safe": 4}


def test_completed_batch_rejects_changed_pair_file(tmp_path):
    pairs = tmp_path / "pairs"
    scenarios = tmp_path / "scenarios"
    pairs.mkdir()
    scenarios.mkdir()
    (pairs / "pairs.jsonl").write_text('{"context_id":"one"}\n')
    (scenarios / "summary.json").write_text("{}")
    record = {
        "plan_sha256": "plan", "start_index": 0, "sampled_scenes": 4,
        "pairs_sha256": calculate_file_sha256(pairs / "pairs.jsonl"),
        "scenario_summary_sha256": calculate_file_sha256(scenarios / "summary.json"),
    }
    (pairs / "summary.json").write_text(json.dumps(record))
    assert paired._batch_result(pairs, scenarios, "plan", 0, 4) == record
    (pairs / "pairs.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="differs"):
        paired._batch_result(pairs, scenarios, "plan", 0, 4)


def test_completed_scenarios_require_same_seed_and_scene_range(tmp_path):
    config, _ = read_configuration(paired.DEFAULT_CONFIG)
    manifest = {
        "dataset_id": "dataset", "config": config.to_record(),
        "scene_source": {
            "seed": config.dataset.seed,
            "settings": {"start_index": 4, "count": 4, "total_count": 8},
        },
    }
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(manifest))
    summary = {
        "dataset_id": "dataset",
        "artifacts": {"frozen.json": calculate_file_sha256(frozen)},
    }
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "status.json").write_text(json.dumps({
        "state": "complete",
        "summary_sha256": calculate_file_sha256(tmp_path / "summary.json"),
    }))
    assert paired._completed_scenarios(tmp_path, config, 4, 4, 8) == summary
    with pytest.raises(ValueError, match="differs"):
        paired._completed_scenarios(tmp_path, config, 0, 4, 8)
