"""Gentle wide-detour curves: scene geometry, targets, audit and retrieval."""

import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend.experiments.local_sdf_independent.score_context import (
    ClassBank,
    context_features,
    run_context_scoring,
)
from backend.src.trajectory_flow.format_local_dataset import (
    run_local_dataset_generation,
)
from backend.src.trajectory_flow.generate_local_scenes import (
    rasterize_sdf,
    run_local_scene_generation,
    wide_road_profile,
    wide_road_shape,
)
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.read_local_dataset import (
    read_local_metadata,
    read_local_scene,
    read_scene_manifest,
)
from backend.src.trajectory_flow.sample_local_references import (
    build_reference_spline,
    nominal_lateral,
)

ROOT = Path(__file__).resolve().parents[2]


def config():
    with (ROOT / 'backend/experiments/local_sdf_training/curved_endpoints.toml').open('rb') as stream:
        return LocalDatasetConfig.from_record(tomllib.load(stream))


@pytest.mark.parametrize('scenario', ['clear', 'detour', 'nonblocking'])
def test_scene_bends_and_obstacles_follow_road(scenario):
    cfg = config()
    rng = np.random.default_rng(19)
    signs = set()
    for _ in range(30):
        scene = run_local_scene_generation(rng, scenario, cfg.dataset, 1)
        center, width, curvature = wide_road_profile(scene.polygon)
        signs.add(np.sign(curvature))
        assert 5. - 1e-9 <= width <= 6. + 1e-9
        assert abs(scene.goal[1] - center - .5*curvature*scene.goal[0]**2) <= .5 + 1e-9
        assert curvature == 0. or .015 - 1e-9 <= abs(curvature) <= .03 + 1e-9
        if len(scene.circles):
            x, y, radius = scene.circles[0]
            offset = y - center - .5*curvature*x**2
            if scenario == 'detour':
                assert -.25 - 1e-9 <= offset <= -.10 + 1e-9
            else:
                assert radius + .25 + .35 + .15 - .5 - 1e-9 <= offset <= width/2-radius + 1e-9
        if curvature:
            straight = scene.polygon.copy()
            straight[:, 1] -= .5*curvature*straight[:, 0]**2
            road = replace(scene, circles=np.empty((0, 3)))
            assert not np.array_equal(rasterize_sdf(road, cfg.grid),
                                      rasterize_sdf(replace(road, polygon=straight), cfg.grid))
    assert signs == {-1., 0., 1.}


def test_curved_reference_keeps_initial_state_and_separates_detour():
    cfg = config()
    rng = np.random.default_rng(4)
    scene = next(s for s in (run_local_scene_generation(rng, 'clear', cfg.dataset, 1)
                             for _ in range(30)) if wide_road_profile(s.polygon)[2] != 0.)
    bend = .5*wide_road_profile(scene.polygon)[2]*scene.goal[0]**2
    x, y = build_reference_spline(scene, 8., 1.5, 0., 0., bend=bend)
    np.testing.assert_allclose([x(0), y(0), x.deriv()(0)/8, y.deriv()(0), y.deriv(2)(0)],
                               [0., 0., scene.speed, 0., 0.], atol=1e-9)
    np.testing.assert_allclose([x(1), y(1)], scene.goal, atol=1e-9)
    assert y(.5) - nominal_lateral(scene.goal[1], bend, .5) == pytest.approx(1.5)
    assert nominal_lateral(scene.goal[1], bend, .5) != pytest.approx(.5*scene.goal[1])


@pytest.mark.parametrize('variable', [False, True])
def test_curved_dataset_roundtrip(tmp_path, variable):
    cfg = config()
    cfg = replace(cfg, dataset=replace(cfg.dataset, include_s_bends=variable))
    cfg = replace(cfg, dataset=replace(cfg.dataset, train_groups_per_scenario=2,
                                       validation_groups_per_scenario=2, test_groups_per_scenario=2))
    root = tmp_path / 'curves'
    report = run_local_dataset_generation(cfg, root)
    assert report['geometry_count'] == 18 and report['target_count'] == 72
    _, frozen = read_local_metadata(root)
    rows = read_scene_manifest(root, frozen)
    bends = []
    for row in rows:
        data = read_local_scene(root, row, frozen)
        if row['scenario'] == 'clear':
            bends.append(wide_road_shape(data['polygon'])[2])
        assert np.min(data['clearance']) >= cfg.dataset.clearance
    assert min(bends) < 0 < max(bends)
    with pytest.raises(ValueError, match='gentle bends'):
        replace(cfg.dataset, curvature=(.02, .04))


@pytest.mark.parametrize('scenario', ['clear', 'detour'])
def test_curved_knn_uses_signed_bend_and_accepts_matching_schema(scenario):
    cfg = config()
    rng = np.random.default_rng(10)
    scene = run_local_scene_generation(rng, scenario, cfg.dataset, 1)
    query = context_features(scene, curved=True)
    assert query.shape == (6 if scenario == 'clear' else 9,)
    assert query[5] == pytest.approx(wide_road_profile(scene.polygon)[2])
    alternative = query.copy()
    alternative[5] += .025
    bank = ClassBank(('other', 'match'), (None, None), np.stack([alternative, query]),
                     np.array([[[0.]], [[2.]]]))
    unsafe = None if scenario == 'clear' else bank
    result = run_context_scoring(query, np.zeros((1, 1)), bank, unsafe, 1)
    assert result.safe_indices == (1,) and result.safe == 2.
    with pytest.raises(ValueError, match='bank or context K'):
        run_context_scoring(context_features(scene), np.zeros((1, 1)), bank, unsafe, 1)


@pytest.mark.parametrize('scenario', ['clear', 'detour', 'nonblocking'])
def test_variable_road_has_five_shapes_and_road_relative_geometry(scenario):
    cfg = config()
    settings = replace(cfg.dataset, include_s_bends=True)
    rng = np.random.default_rng(19)
    types = set()
    for _ in range(60):
        scene = run_local_scene_generation(rng, scenario, settings, 1)
        offset, width, k, q = wide_road_shape(scene.polygon)
        length = scene.goal[0]
        types.add((np.sign(k), np.sign(q)))
        assert q == pytest.approx(0. if q == 0. else -k, abs=1e-9)
        x = scene.polygon[:65, 0]
        center = (scene.polygon[:65, 1] + scene.polygon[65:, 1][::-1])/2
        np.testing.assert_allclose(center, offset + k*x*x/2 + q*x**3/(3*length), atol=1e-9)
        assert abs(scene.goal[1] - offset - k*length**2/2 - q*length**2/3) <= .5 + 1e-9
        if q:
            assert k*(k+2*q) < 0
            mirrored = scene.polygon * [1, -1]
            np.testing.assert_allclose(wide_road_shape(mirrored), [-offset, width, -k, -q], atol=1e-9)
            with pytest.raises(ValueError, match='S-bends'):
                wide_road_profile(scene.polygon)
        if len(scene.circles):
            ox, oy, radius = scene.circles[0]
            lateral = oy-offset-k*ox**2/2-q*ox**3/(3*length)
            if scenario == 'detour':
                assert -.25 - 1e-9 <= lateral <= -.10 + 1e-9
            else:
                assert radius+.25+.35+.15-.5-1e-9 <= lateral <= width/2-radius+1e-9
    assert types == {(0., 0.), (-1., 0.), (1., 0.), (-1., 1.), (1., -1.)}


def test_s_bend_reference_and_context_separate_same_endpoints():
    cfg = config()
    settings = replace(cfg.dataset, include_s_bends=True)
    rng = np.random.default_rng(4)
    scene = next(s for s in (run_local_scene_generation(rng, 'clear', settings, 1)
                             for _ in range(60)) if wide_road_shape(s.polygon)[3])
    _, _, k, q = wide_road_shape(scene.polygon)
    length = scene.goal[0]
    bend, cubic = .5*k*length**2, q*length**2/3
    x, y = build_reference_spline(scene, 8., 1.5, 0., 0., bend=bend, cubic=cubic)
    np.testing.assert_allclose([x(0), y(0), x.deriv()(0)/8, y.deriv()(0), y.deriv(2)(0)],
                               [0., 0., scene.speed, 0., 0.], atol=1e-9)
    np.testing.assert_allclose([x(1), y(1)], scene.goal, atol=1e-9)
    assert y(.5)-nominal_lateral(scene.goal[1], bend, .5, cubic=cubic) == pytest.approx(1.5)
    assert nominal_lateral(scene.goal[1], bend, .5, cubic=cubic) != pytest.approx(
        nominal_lateral(scene.goal[1], bend, .5))
    query = context_features(scene, variable=True)
    assert query.shape == (7,) and query[6] == pytest.approx(q)
    alternative = query.copy()
    alternative[6] = 0.
    bank = ClassBank(('other', 'match'), (None, None), np.stack([alternative, query]),
                     np.array([[[0.]], [[2.]]]))
    assert run_context_scoring(query, np.zeros((1, 1)), bank, None, 1).safe_indices == (1,)
    with pytest.raises(ValueError, match='S-bends'):
        replace(settings, curvature=(0., 0.))


@pytest.mark.parametrize('scenario', ['clear', 'detour', 'nonblocking'])
def test_sharp_turn_angle_range_and_grid(scenario):
    with (ROOT / 'backend/experiments/local_sdf_training/sharp_bends_45.toml').open('rb') as stream:
        cfg = LocalDatasetConfig.from_record(tomllib.load(stream))
    rng = np.random.default_rng(19)
    types, fractions = set(), []
    for _ in range(60):
        scene = run_local_scene_generation(rng, scenario, cfg.dataset, 1)
        _, _, k, q = wide_road_shape(scene.polygon)
        types.add((np.sign(k), np.sign(q)))
        length = scene.goal[0]
        x = np.linspace(0., length, 101)
        angle = np.degrees(np.arctan(np.max(np.abs(k*x + q*x*x/length))))
        if k:
            lower = np.degrees(np.arctan(.03*length/(4 if q else 1)))
            assert lower-1e-8 <= angle <= 45.+1e-8
            fractions.append((angle-lower)/(45.-lower))
        else:
            assert angle == 0.
        assert cfg.grid.y_min <= scene.polygon[:, 1].min() <= scene.polygon[:, 1].max() <= cfg.grid.y_max
        assert rasterize_sdf(scene, cfg.grid).shape == (89, 65)
    assert types == {(0., 0.), (-1., 0.), (1., 0.), (-1., 1.), (1., -1.)}
    assert min(fractions) < .15 and max(fractions) > .85
    with pytest.raises(ValueError, match='Turn-angle'):
        replace(cfg.dataset, max_turn_angle_deg=46.)
    with pytest.raises(ValueError, match='Turn-angle'):
        replace(cfg.dataset, max_turn_angle_deg=1.)
