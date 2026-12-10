"""Moving boundary conditions survive arbitrary latent residuals and field mixing."""

import numpy as np
import pytest
import torch
from scipy.interpolate import CubicSpline

from backend.src.trajectory_flow.continuous_local_sdf import (
    ContinuousSDFArchitecture, ContinuousSDFRepresentation,
    ContinuousSDFTrajectoryFlowModel,
)
from backend.src.trajectory_flow.local_sdf_model import NOMINAL_GUIDANCE, make_local_context
from backend.experiments.local_sdf_repair.repair_field import Correction, RepairedField
from backend.src.codre.build_steering_schedules import build_constant_steering_schedule
from backend.src.trajectory_flow.sample import run_flow_sampling


@pytest.mark.parametrize('speed', [.85, 1.1])
@pytest.mark.parametrize('goal_y', [-.8, 0., .8])
def test_decoder_keeps_moving_boundaries_without_terminal_stop(speed, goal_y):
    codec = ContinuousSDFRepresentation(32, 12, .25)
    rng = np.random.default_rng(4)
    latents = np.tile(np.r_[speed, 0., 8.5, goal_y, np.zeros(24)], (20, 1))
    latents[1:, 4:] = rng.normal(size=(19, 24))
    paths = codec.decode(latents)
    curve = CubicSpline(np.arange(33)*.25, paths, axis=1)
    np.testing.assert_allclose(paths[:, 0], 0., atol=1e-10)
    np.testing.assert_allclose(paths[:, -1], np.tile([8.5, goal_y], (20, 1)), atol=1e-10)
    np.testing.assert_allclose(curve(0., 1), np.tile([speed, 0.], (20, 1)), atol=1e-9)
    np.testing.assert_allclose(curve(0., 2)[:, 1], 0., atol=1e-9)
    assert curve(8., 1)[0, 0] > 0.
    assert np.ptp(curve(8., 1)[:, 0]) > .01


def test_invalid_zero_speed_is_rejected():
    codec = ContinuousSDFRepresentation(32, 12, .25)
    with pytest.raises(ValueError, match='positive initial speed'):
        codec.decode(np.zeros((1, codec.dimension)))


@pytest.mark.parametrize('strength', [.1, .9, 1.])
@pytest.mark.parametrize('query_y,anchor_y', [(0., 0.), (.7, -.6)])
def test_mixed_field_preserves_live_speed_not_anchor_speed(strength, query_y, anchor_y):
    arch = ContinuousSDFArchitecture(horizon=32, dt=.25, knots=12, width=16,
                                     depth=1, context_width=8)
    model = ContinuousSDFTrajectoryFlowModel(arch, NOMINAL_GUIDANCE)
    grid = arch.grid
    sdf = np.zeros((grid.rows, grid.cols), dtype=np.float32)
    query = make_local_context('query', np.array([8.5, query_y]), .9, sdf, grid, 32, .25)
    anchor = make_local_context('anchor', np.array([8., anchor_y]), 1.1, sdf, grid, 32, .25)
    model.freeze('test')
    correction = Correction('mixed', (0,), (1.,), (anchor,), (), np.zeros((1, model.codec.dimension)))
    field = RepairedField(model, correction, build_constant_steering_schedule(strength, 'constant'))
    path = run_flow_sampling(field, query, 'nominal', seed=2, steps=4, solver='heun').reference
    curve = CubicSpline(np.arange(33)*.25, path)
    np.testing.assert_allclose(curve(0., 1), [.9, 0.], atol=1e-6)
    np.testing.assert_allclose(curve(0., 2)[1], 0., atol=1e-8)
    np.testing.assert_allclose(path[-1], [8.5, query_y], atol=1e-8)
    encoded = model.normalize(torch.as_tensor(path[None]), [query])
    np.testing.assert_allclose(model.decode(encoded)[0].numpy(), path, atol=1e-5)
