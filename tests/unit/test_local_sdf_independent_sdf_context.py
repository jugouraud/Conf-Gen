"""SDF retrieval is physical, normalized and independent of probe evaluation."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.local_sdf_independent.prepare_banks import IndependentDetector
from backend.experiments.local_sdf_independent.score_context import (
    ClassBank,
    run_context_scoring,
    score_fixed_neighbors,
    sdf_context_features,
)
from backend.src.trajectory_flow.generate_local_scenes import EgoFrame, Grid, LocalScene, rasterize_sdf


def scene(offset=0., circles=()):
    return LocalScene(EgoFrame((0., 0.), 0.), np.array([[-2., -2.+offset], [10., -2.+offset],
                                                     [10., 2.+offset], [-2., 2.+offset]]),
                      np.asarray(circles, dtype=float).reshape(-1, 3), np.array([8., 0.]), 1.,
                      'detour' if circles else 'clear', 'geometry', 1)


def test_sdf_rms_and_state_scaling_and_physical_obstacle():
    grid = Grid()
    a, b = scene(), scene(circles=((4., 0., .5),))
    qa, qb = sdf_context_features(a, grid), sdf_context_features(b, grid)
    assert qa.shape == qb.shape == (3+grid.rows*grid.cols,)
    np.testing.assert_allclose(qa[:3], [8., 0., 4.])
    delta = rasterize_sdf(a, grid).astype(float) - rasterize_sdf(b, grid).astype(float)
    assert np.linalg.norm(qa-qb) == pytest.approx(np.sqrt(np.mean(delta**2)))
    assert np.linalg.norm(qa-qb) > 0
    moved = replace(a, goal=np.array([9., 0.]), speed=1.25)
    assert np.linalg.norm(sdf_context_features(moved, grid)-qa) == pytest.approx(np.sqrt(2.))


@pytest.mark.parametrize('joint', [False, True])
def test_sdf_knn_selects_matching_geometry_at_fixed_goal_and_speed(joint):
    grid = Grid()
    a, b = scene(), scene(offset=.75)
    qa, qb = sdf_context_features(a, grid), sdf_context_features(b, grid)
    bank = ClassBank(('far', 'near'), (None, None), np.stack([qb, qa]), np.array([[[0.]], [[2.]]]))
    unsafe = bank if joint else None
    chosen = run_context_scoring(qa, np.zeros((1, 1)), bank, unsafe, 1, context_mode='sdf')
    assert chosen.safe_indices == (1,) and chosen.safe == 2.
    if joint:
        assert chosen.unsafe_indices == (1,) and chosen.unsafe == 2.
    steered = np.array([[1.5]])
    assert score_fixed_neighbors(steered, bank, unsafe, chosen.safe_indices, chosen.unsafe_indices) == (
        run_context_scoring(qa, steered, bank, unsafe, 1, context_mode='sdf'))
    with pytest.raises(ValueError, match='context or probe signature'):
        run_context_scoring(qa, np.zeros((1, 1)), bank, unsafe, 1)
    with pytest.raises(ValueError, match='bank or context K'):
        run_context_scoring(qa[:-1], np.zeros((1, 1)), bank, unsafe, 1, context_mode='sdf')


def test_alternate_features_keep_ids_probes_signatures_and_observed_context(tmp_path):
    grid = Grid()
    a, b = scene(), scene(circles=((4., 0., .5),))
    # Same observed (road-only) SDF; retrieval must still distinguish physical scenes.
    observed = rasterize_sdf(a, grid)
    refs = [SimpleNamespace(scene_id='a', scene=a, sdf=observed),
            SimpleNamespace(scene_id='b', scene=b, sdf=observed)]
    contexts = (object(), object())
    bank = ClassBank(('b', 'a'), contexts, np.zeros((2, 5)), np.arange(2.).reshape(2, 1, 1))
    cfg = SimpleNamespace(grid=grid, dataset=SimpleNamespace(include_nonblocking=False))
    detector = IndependentDetector(None, cfg, np.zeros((1, 1)), np.zeros(1), bank, None, 1)
    alternate = detector.with_context_mode('sdf', refs, tmp_path)
    assert alternate.context_mode == 'sdf' and detector.context_mode == 'handcrafted'
    assert alternate.safe.ids == bank.ids and alternate.safe.contexts is contexts
    assert alternate.safe.signatures is bank.signatures
    assert alternate.states is detector.states and alternate.times is detector.times
    np.testing.assert_allclose(alternate.safe.features[0], sdf_context_features(b, grid))
    np.testing.assert_allclose(alternate.features(refs[0]), sdf_context_features(a, grid))
    assert not np.array_equal(alternate.safe.features[0], alternate.safe.features[1])
    assert not alternate.safe.features.flags.writeable
    with np.load(tmp_path / 'context_features_sdf.npz', allow_pickle=False) as stored:
        assert tuple(stored['safe_ids']) == bank.ids
        np.testing.assert_array_equal(stored['safe_features'], alternate.safe.features)
        assert 'safe_signatures' not in stored.files
