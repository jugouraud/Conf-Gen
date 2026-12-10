"""Incremental preset geometry, target and matched-pair invariants."""
import hashlib
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend.experiments.local_sdf_safety.format_safety_dataset import (
    run_safety_dataset_generation,
)
from backend.experiments.local_sdf_safety.read_safety_dataset import (
    iter_cohort,
    run_dataset_audit,
)
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.sample_safety_pairs import (
    choose_compatible_pair,
    generate_model_reference,
)
from backend.src.trajectory_flow.format_local_dataset import (
    run_local_dataset_generation,
)
from backend.src.trajectory_flow.generate_local_scenes import run_local_scene_generation
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    read_local_scene,
    read_scene_manifest,
)
from backend.src.trajectory_flow.sample_local_references import (
    build_reference_spline,
    run_local_reference_sampling,
)

ROOT = Path(__file__).resolve().parents[2]


def wide_config():
    with (ROOT / "backend/experiments/local_sdf_training/wide_detour.toml").open("rb") as stream:
        return LocalDatasetConfig.from_record(tomllib.load(stream))


def safety_config():
    with (ROOT / "backend/experiments/local_sdf_safety/wide_detour.toml").open("rb") as stream:
        return SafetySettings(**tomllib.load(stream))


def test_wide_dataset_roundtrip_and_split_contract(tmp_path):
    cfg = wide_config()
    cfg = replace(cfg, dataset=replace(cfg.dataset, train_groups_per_scenario=1,
                                       validation_groups_per_scenario=1, test_groups_per_scenario=1))
    root = tmp_path / "wide"
    report = run_local_dataset_generation(cfg, root)
    assert report["geometry_count"] == 6 and report["target_count"] == 24
    _, frozen = read_local_metadata(root)
    rows = read_scene_manifest(root, frozen)
    for split in ("train", "validation", "test"):
        balance = report["scenario_balance"][split]
        assert set(balance) == {"clear", "detour"}
        assert balance["clear"]["direct"] == 4
        assert balance["detour"]["left"] == balance["detour"]["right"] == 2
    for row in rows:
        data = read_local_scene(root, row, frozen)
        np.testing.assert_allclose(data["goal"][1], 0., atol=1e-10)
        assert len(data["circles"]) == int(row["scenario"] == "detour")
        assert np.min(data["clearance"]) >= .35
        if row["scenario"] == "detour":
            assert np.min(np.max(np.abs(data["states"][:, :, 1]), axis=1)) >= 1.5 - 1e-9
        else:
            np.testing.assert_allclose(data["states"][:, :, 1], 0., atol=1e-10)


def test_flexible_endpoint_dataset_roundtrip(tmp_path):
    cfg = wide_config()
    cfg = replace(cfg, dataset=replace(cfg.dataset, start_offset=.5, goal_offset=.5,
                                       include_nonblocking=True, train_groups_per_scenario=1,
                                       validation_groups_per_scenario=1, test_groups_per_scenario=1))
    root = tmp_path / "flexible"
    report = run_local_dataset_generation(cfg, root)
    assert report["geometry_count"] == 9 and report["target_count"] == 36
    for split in ("train", "validation", "test"):
        assert report["scenario_balance"][split]["nonblocking"]["direct"] == 4
    _, frozen = read_local_metadata(root)
    assert frozen.dataset.start_offset == frozen.dataset.goal_offset == .5
    goals, centers = [], []
    for row in read_scene_manifest(root, frozen):
        data = read_local_scene(root, row, frozen)
        low, high = data["polygon"][:, 1].min(), data["polygon"][:, 1].max()
        center = (low+high)/2
        goals.append(data["goal"][1])
        centers.append(center)
        assert abs(center) <= .5 + 1e-9
        assert abs(data["goal"][1] - center) <= .5 + 1e-9
        np.testing.assert_allclose(data["states"][:, 0, :2], 0., atol=1e-10)
        np.testing.assert_allclose(data["states"][:, -1, :2],
                                   np.tile(data["goal"], (row["references"], 1)), atol=1e-7)
        assert np.min(data["clearance"]) >= .35
        if row["scenario"] == "nonblocking":
            assert data["circles"].shape == (1, 3)
            assert np.all(data["deviation_side"] == 0)
            _, y, radius = data["circles"][0]
            assert min(abs(y), abs(y - data["goal"][1])) - radius >= .25 + .35 + .15 - 1e-9
            assert low - 1e-9 <= y-radius and y+radius <= high + 1e-9
    assert min(goals) < 0 < max(goals)
    assert min(centers) < 0 < max(centers)
    with pytest.raises(ValueError, match="endpoint offsets"):
        replace(cfg.dataset, goal_offset=3.)


def test_wide_policy_does_not_fall_back_to_direct_or_small_detours():
    cfg = wide_config()
    rng = np.random.default_rng(4)
    scene = run_local_scene_generation(rng, "detour", cfg.dataset, 1)
    # A direct path is available, but the experimental policy still demands a detour.
    scene = replace(scene, circles=np.empty((0, 3)))
    settings = replace(cfg.dataset, lateral_deviation=(8., 9.))
    rows, reasons = run_local_reference_sampling(scene, rng, settings, cfg.vehicle, grid=cfg.grid)
    assert not rows and sum(reasons.values()) == settings.candidates_per_side
    with pytest.raises(ValueError, match="Wide-detour"):
        replace(cfg.dataset, extra_obstacles=1)


def test_wide_pair_metrics_use_original_model_paths_and_cross_clearance():
    cfg, settings = wide_config(), safety_config()
    base = run_local_scene_generation(np.random.default_rng(17), "detour", cfg.dataset, 1)
    # Deterministic inference boundary double; no claim of trained-model yield.
    safe_scene = replace(base, circles=np.array([[4.0, -.2, .45]]), goal=np.array([8., 0.]), speed=1.)
    unsafe_scene = replace(safe_scene, circles=np.array([[4.2, 0., .45]]))
    def sampler(scene_id, scene, sdf, seed):
        path = build_reference_spline(scene, 8., 1.5 if scene.circles[0, 1] < 0 else 0., 0., 0.)
        u = np.linspace(0, 1, 33)
        return np.column_stack([p(u) for p in path])
    safe = generate_model_reference(safe_scene, "wide", 9, cfg, settings, sampler)
    unsafe = generate_model_reference(unsafe_scene, "wide", 9, cfg, settings, sampler)
    pair, _ = choose_compatible_pair([safe, unsafe], settings)
    assert pair is not None
    _, _, metrics = pair
    assert metrics["trajectory_separation_m"] == pytest.approx(1.5)
    assert metrics["safe_detour_m"] == pytest.approx(1.5)
    assert metrics["cross_clearance_lower_m"] >= .20
    assert unsafe.report["clearance_upper_m"] <= -.10
    for key, value, reason in (
        ("minimum_trajectory_separation_m", 1.6, "insufficient_trajectory_separation"),
        ("minimum_safe_detour_m", 1.6, "insufficient_safe_detour"),
        ("minimum_cross_clearance_m", 2., "no_cross_scene_feasibility_witness"),
    ):
        pair, rejected = choose_compatible_pair([safe, unsafe], replace(settings, **{key: value}))
        assert pair is None and rejected[reason] == 1
        with pytest.raises(ValueError, match=key):
            replace(settings, **{key: float("nan")})


def test_wide_safety_cohort_roundtrip(tmp_path, monkeypatch):
    cfg = wide_config()
    settings = replace(safety_config(), reference_pairs=1, paired_test_pairs=1,
                       calibration_scenes=2, generalization_scenes=2, seeds_per_scene=2,
                       candidate_budget=7, coarse_directions=3, refinement_rounds=0,
                       max_total_candidates=200)
    # Keep the real search, validator, serialization and audit; replace only
    # scene draws and expensive model inference with deterministic fixtures.
    def fixed_scene(rng, scenario, data, side):
        scene = run_local_scene_generation(np.random.default_rng(17), scenario, data, 1)
        return replace(scene, geometry_id=hashlib.sha256(rng.bytes(16)).hexdigest(),
                       circles=np.array([[4., 0., .45]]) if scenario == "detour" else np.empty((0, 3)),
                       speed=1., goal=np.array([8., 0.]))

    def sampler(scene_id, scene, sdf, seed):
        amplitude = 1.5 if len(scene.circles) and scene.circles[0, 0] < 4. else 0.
        path = build_reference_spline(scene, 8., amplitude, 0., 0.)
        return np.column_stack([p(np.linspace(0, 1, 33)) for p in path])

    monkeypatch.setattr("backend.experiments.local_sdf_safety.format_safety_dataset.run_local_scene_generation",
                        fixed_scene)
    output = tmp_path / "safety"
    report = run_safety_dataset_generation(cfg, settings, set(), {"model_revision": "test-double"}, sampler, output)
    assert report["status"] == "complete"
    assert run_dataset_audit(output, set()) == {
        "reference": 1, "calibration": 2, "paired_test": 1, "generalization_test": 2}
    for split in ("reference", "paired_test"):
        row = next(iter_cohort(output, split))
        assert row["scenario"] == "detour"
        assert row["compatibility"]["trajectory_separation_m"] >= 1.
        assert row["compatibility"]["safe_detour_m"] >= 1.25
    assert {row["scenario"] for row in iter_cohort(output, "calibration")} == {"clear", "detour"}
