from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from backend.src.trajectory_flow.generate_local_scenes import (
    EgoFrame, LocalScene, forbidden_distance, rasterize_sdf,
)
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.sample_local_references import (
    build_reference_spline,
    run_local_reference_sampling,
)
from backend.src.trajectory_flow.validate_local_reference import run_reference_validation


def test_ego_frame_roundtrip():
    frame = EgoFrame((12., -5.), 1.1)
    states = np.array([[0., 0., 0., 1., 0.], [3., 2., -.1, 1.4, .2]])
    np.testing.assert_allclose(frame.states_to_local(frame.states_to_world(states)), states, atol=1e-12)
    np.testing.assert_allclose(frame.to_local(frame.to_world(states[:, :2])), states[:, :2], atol=1e-12)


def _straight_scene(circles=()):
    return LocalScene(EgoFrame((0., 0.), 0.), np.array([[-2., -2.], [10., -2.], [10., 2.], [-2., 2.]]),
                      np.array(circles, dtype=float).reshape(-1, 3), np.array([8., 0.]), 1., "clear", "test", 1)


def test_sdf_represents_union_of_road_boundary_and_obstacle():
    config = LocalDatasetConfig()
    scene = _straight_scene([(4., 0., .5)])
    sdf = rasterize_sdf(scene, config.grid)
    assert sdf.shape == (config.grid.rows, config.grid.cols)
    for x, y, sign in [(0., 0., 1), (4., 0., -1), (0., 3., -1)]:
        j = round((x - config.grid.x_min) / config.grid.resolution)
        i = round((y - config.grid.y_min) / config.grid.resolution)
        assert sign * sdf[i, j] > 0
        assert sign * forbidden_distance(np.array([x, y]), scene) > 0


def test_continuous_bicycle_validation_accepts_feasible_path_and_rejects_collision():
    config = LocalDatasetConfig()
    settings = config.dataset
    clear = _straight_scene()
    path = build_reference_spline(clear, settings.horizon * settings.dt, 0., 0., 0.)
    result, states = run_reference_validation(clear, path, settings, config.vehicle, grid=config.grid)
    assert result['reason'] == 'accepted'
    np.testing.assert_allclose(states[0], [0., 0., 0., 1., 0.], atol=1e-10)
    np.testing.assert_allclose(states[-1, :2], clear.goal, atol=1e-10)
    assert result['clearance_lower_m'] >= settings.clearance
    blocked = _straight_scene([(4.125, 0., .01)])
    rejected, states = run_reference_validation(blocked, path, settings, config.vehicle, grid=config.grid)
    assert rejected['reason'] == 'clearance' and states is None


def test_dynamics_and_grid_constraints_reject_invalid_path():
    config = LocalDatasetConfig()
    scene = _straight_scene()
    settings = config.dataset
    fast = (Polynomial([0., 80.]), Polynomial([0.]))
    rejected, states = run_reference_validation(scene, fast, settings, config.vehicle, grid=config.grid)
    assert rejected['reason'] == 'dynamic_limits' and states is None
    with pytest.raises(ValueError, match='symmetric'):
        replace(config, grid=replace(config.grid, y_min=-5.))


def test_small_dataset_is_reproducible_and_geometry_disjoint(tmp_path):
    import json

    from backend.src.trajectory_flow.format_local_dataset import run_local_dataset_generation

    cfg = LocalDatasetConfig()
    cfg = replace(cfg, dataset=replace(cfg.dataset, train_groups_per_scenario=1,
                                       validation_groups_per_scenario=1, test_groups_per_scenario=1))
    first = tmp_path / 'a'
    second = tmp_path / 'b'
    meta = run_local_dataset_generation(cfg, first)
    again = run_local_dataset_generation(cfg, second)
    assert meta['manifest_sha256'] == again['manifest_sha256']
    assert meta['target_count'] == 48 and meta['geometry_count'] == 12
    rows = [json.loads(line) for line in (first / 'scenes.jsonl').read_text().splitlines()]
    groups = {}
    for row in rows:
        groups.setdefault(row['geometry_id'], set()).add(row['split'])
    assert all(len(splits) == 1 for splits in groups.values())
    for split in meta['scenario_balance'].values():
        for scenario in split.values():
            assert scenario['left'] == scenario['right']
            assert scenario['left'] + scenario['right'] + scenario['direct'] == scenario['targets']
        assert split['clear']['direct'] == split['clear']['targets']
    assert min(s['min'] for s in meta['clearance_lower_bound_m'].values()) >= cfg.dataset.clearance


@pytest.mark.parametrize("scenario", ["clear", "passage", "asymmetric", "detour"])
def test_unobstructed_direct_path_preferred_regardless_of_scenario(scenario):
    config = LocalDatasetConfig()
    scene = replace(_straight_scene([(4., 1.5, .25)]), scenario=scenario)
    rows, _ = run_local_reference_sampling(scene, np.random.default_rng(7), config.dataset,
                                           config.vehicle, grid=config.grid)
    assert len(rows) == config.dataset.references_per_scene
    for row in rows:
        assert row["deviation_side"] == 0
        np.testing.assert_allclose(row["states"][:, 1], 0., atol=1e-12)
        assert row["clearance_lower_m"] >= config.dataset.clearance
    assert np.max(np.abs(rows[0]["states"][:, 0] - rows[1]["states"][:, 0])) >= config.dataset.minimum_path_difference


def test_blocked_direct_path_uses_feasible_detour():
    config = LocalDatasetConfig()
    scene = replace(_straight_scene([(4., 0., .35)]), scenario="passage")
    rows, rejected = run_local_reference_sampling(scene, np.random.default_rng(7), config.dataset,
                                                  config.vehicle, grid=config.grid)
    assert rejected["clearance"] > 0
    assert len(rows) == config.dataset.references_per_scene
    for row in rows:
        assert abs(row["deviation_side"]) == 1
        assert row["clearance_lower_m"] >= config.dataset.clearance
        assert abs(row["amplitude_m"]) < config.dataset.lateral_deviation[1]
        np.testing.assert_allclose(row["states"][0], [0., 0., 0., 1., 0.], atol=1e-10)


def test_direct_scene_does_not_detour_to_fill_diversity_quota():
    config = LocalDatasetConfig()
    settings = replace(config.dataset, speed_variation=0.)
    rows, rejected = run_local_reference_sampling(_straight_scene(), np.random.default_rng(7),
                                                  settings, config.vehicle, grid=config.grid)
    assert len(rows) == 1 and rows[0]["deviation_side"] == 0
    assert not rejected  # No pointless repeats of the same speed profile.


def test_off_axis_direct_reference_preserves_initial_heading():
    config = LocalDatasetConfig()
    scene = replace(_straight_scene(), goal=np.array([8., .6]))
    rows, _ = run_local_reference_sampling(scene, np.random.default_rng(7), config.dataset,
                                           config.vehicle, grid=config.grid)
    assert len(rows) == config.dataset.references_per_scene
    for row in rows:
        assert row["deviation_side"] == 0
        np.testing.assert_allclose(row["states"][0], [0., 0., 0., 1., 0.], atol=1e-10)
        np.testing.assert_allclose(row["states"][-1, :2], scene.goal, atol=1e-10)
