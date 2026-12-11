"""Learned retrieval uses the exact frozen scene encoder and physical SDF."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.experiments.local_sdf_independent.prepare_banks import (
    IndependentDetector,
    retrieval_features,
)
from backend.experiments.local_sdf_independent.score_context import (
    ClassBank,
    run_context_scoring,
    score_fixed_neighbors,
)
from backend.src.trajectory_flow.generate_local_scenes import (
    EgoFrame,
    Grid,
    LocalScene,
    rasterize_sdf,
)
from backend.src.trajectory_flow.local_sdf_model import (
    NOMINAL_GUIDANCE,
    SDFArchitecture,
    SDFTrajectoryFlowModel,
    make_local_context,
)


def scene(offset=0., circles=()):
    return LocalScene(EgoFrame((0., 0.), 0.), np.array([[-2., -2.+offset], [10., -2.+offset],
                                                     [10., 2.+offset], [-2., 2.+offset]]),
                      np.asarray(circles, dtype=float).reshape(-1, 3), np.array([8., 0.]), 1.,
                      'detour' if circles else 'clear', 'geometry', 1)


@pytest.fixture
def encoder():
    grid = Grid()
    cfg = SimpleNamespace(grid=grid, dataset=SimpleNamespace(horizon=8, dt=.25, include_nonblocking=False))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = SDFTrajectoryFlowModel(SDFArchitecture(horizon=8, dt=.25, knots=4,
                                                        grid=grid, context_width=16), NOMINAL_GUIDANCE)
    model.freeze('test-encoder')
    return cfg, model


def test_sdf_retrieval_equals_drift_scene_embedding(encoder):
    cfg, model = encoder
    a, b = scene(), scene(circles=((4., 0., .5),))
    c = make_local_context('physical', b.goal, b.speed, rasterize_sdf(b, cfg.grid),
                           cfg.grid, cfg.dataset.horizon, cfg.dataset.dt)
    # Capture the actual tensor consumed by the frozen flow network.
    inputs = []
    hook = model.flow_net.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach()))
    try:
        with torch.inference_mode():
            model.drift(torch.zeros(model.codec.dimension), .5, c, 'nominal')
    finally:
        hook.remove()
    start = model.codec.dimension - 4 + 5
    expected = inputs[0][0, start:start+model.architecture.context_width].cpu().numpy()
    qb = retrieval_features(b, cfg, 'sdf', model)
    np.testing.assert_array_equal(qb, expected)
    assert qb.shape == (16,)
    assert not np.array_equal(qb, retrieval_features(a, cfg, 'sdf', model))
    moved = replace(b, goal=np.array([9., 0.]), speed=1.25)
    assert not np.array_equal(qb, retrieval_features(moved, cfg, 'sdf', model))
    model.assert_frozen()


@pytest.mark.parametrize('joint', [False, True])
def test_sdf_knn_selects_matching_geometry_at_fixed_goal_and_speed(joint, encoder):
    cfg, model = encoder
    a, b = scene(), scene(offset=.75)
    qa, qb = (retrieval_features(s, cfg, 'sdf', model) for s in (a, b))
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


def test_alternate_features_keep_ids_probes_signatures_and_observed_context(tmp_path, encoder):
    cfg, model = encoder
    grid = cfg.grid
    a, b = scene(), scene(circles=((4., 0., .5),))
    # Same observed (road-only) SDF; retrieval must still distinguish physical scenes.
    observed = rasterize_sdf(a, grid)
    refs = [SimpleNamespace(scene_id='a', scene=a, sdf=observed),
            SimpleNamespace(scene_id='b', scene=b, sdf=observed)]
    contexts = (object(), object())
    bank = ClassBank(('b', 'a'), contexts, np.zeros((2, 5)), np.arange(2.).reshape(2, 1, 1))
    detector = IndependentDetector(model, cfg, np.zeros((1, 1)), np.zeros(1), bank, None, 1)
    alternate = detector.with_context_mode('sdf', refs, tmp_path)
    assert alternate.context_mode == 'sdf' and detector.context_mode == 'handcrafted'
    assert alternate.safe.ids == bank.ids and alternate.safe.contexts is contexts
    assert alternate.safe.signatures is bank.signatures
    assert alternate.states is detector.states and alternate.times is detector.times
    np.testing.assert_allclose(alternate.safe.features[0], retrieval_features(b, cfg, 'sdf', model))
    np.testing.assert_allclose(alternate.features(refs[0]), retrieval_features(a, cfg, 'sdf', model))
    assert not np.array_equal(alternate.safe.features[0], alternate.safe.features[1])
    assert not alternate.safe.features.flags.writeable
    with np.load(tmp_path / 'context_features_sdf.npz', allow_pickle=False) as stored:
        assert tuple(stored['safe_ids']) == bank.ids
        np.testing.assert_array_equal(stored['safe_features'], alternate.safe.features)
        assert 'safe_signatures' not in stored.files
