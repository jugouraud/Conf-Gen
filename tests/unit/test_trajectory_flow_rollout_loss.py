"""Differentiable rollout must match inference and penalize obstacle intersections."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from backend.src.control.contracts import Context
from backend.src.mpc.geometry import Obstacle
from backend.src.trajectory_flow.data import FlowExample
from backend.src.trajectory_flow.focused_loss import (
    integrate_heun_latents,
    path_geometry_losses,
    prepare_loss_geometry,
    rollout_losses,
)
from backend.src.trajectory_flow.model import FlowArchitecture, TrajectoryFlowModel
from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.train import TrainingSettings

pytestmark = pytest.mark.unit


def _example():
    obstacle = Obstacle(tuple((1.0, 0.0) for _ in range(5)), 0.12)
    context = Context(
        "rollout-risk", 0, (0.0, 0.0), (2.0, 0.0), (obstacle,), 0.2, 4,
        features=(0.0, 0.0, -1.0, 3.0, -1.0, 2.0),
    )
    safe = np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 0.5],
                     [1.5, 0.5], [2.0, 0.0]])
    return FlowExample(context, "nominal", safe, context.episode)


def _model(row):
    torch.manual_seed(21)
    model = TrajectoryFlowModel(
        FlowArchitecture(horizon=4, dt=0.2, width=32, depth=2, context_width=16),
        {"nominal": {"side": 0, "speed_scale": 1.0, "obstacle_index": 0}},
    )
    model.set_normalization(row.target[None], [row.context])
    return model


def test_swept_barrier_uses_nearby_segments_and_backpropagates():
    row = _example()
    model = _model(row)
    x1 = model.normalize(torch.as_tensor(row.target[None], dtype=torch.float32), [row.context])
    geometry = prepare_loss_geometry(
        model, (row,), x1, footprint_radius=0.15,
        clearance_margin_m=0.12, focus_sigma_m=0.5,
    )
    straight = np.column_stack((np.linspace(0, 2, 5), np.zeros(5)))
    generated = model.normalize(torch.as_tensor(straight[None], dtype=torch.float32),
                                [row.context]).detach().requires_grad_(True)
    focus, barrier = path_geometry_losses(
        model, generated, x1, geometry, torch.ones(1, dtype=torch.bool),
        clearance_margin_m=0.12,
    )
    assert focus > 0
    assert barrier > 0.01
    (focus + barrier).backward()
    assert generated.grad[:, 4:].abs().sum() > 0
    null_focus, null_barrier = path_geometry_losses(
        model, generated.detach(), x1, geometry, torch.zeros(1, dtype=torch.bool),
        clearance_margin_m=0.12,
    )
    assert null_focus == 0 and null_barrier == 0


def test_differentiable_heun_agrees_with_sampler_and_updates_weights():
    row = _example()
    model = _model(row)
    seed = 31
    x0 = model.initialize(row.context, np.random.default_rng(seed), None)[None]
    with torch.no_grad():
        x_end = integrate_heun_latents(model, x0, (row,), steps=4)
        predicted = model.decode(x_end)[0].numpy()
    model.freeze("rollout-check")
    sampled = run_flow_sampling(model, row.context, "nominal",
                                seed=seed, steps=4, solver="heun")
    np.testing.assert_allclose(predicted, sampled.reference, atol=1e-5, rtol=0)
    trainable = _model(row)
    x1 = trainable.normalize(torch.as_tensor(row.target[None], dtype=torch.float32),
                             [row.context])
    geometry = prepare_loss_geometry(
        trainable, (row,), x1, footprint_radius=0.15,
        clearance_margin_m=0.12, focus_sigma_m=0.5,
    )
    focus, barrier = rollout_losses(
        trainable, x0, x1, (row,), geometry,
        steps=4, clearance_margin_m=0.12,
    )
    (focus + barrier).backward()
    assert any(param.grad is not None and param.grad.abs().sum() > 0
               for param in trainable.flow_net.parameters())


@pytest.mark.parametrize("field,value", [
    ("rollout_steps", 0),
    ("rollout_batch_size", 0),
    ("rollout_focus_weight", -1),
    ("rollout_clearance_weight", float("nan")),
])
def test_invalid_rollout_settings_rejected(field, value):
    with pytest.raises(ValueError):
        TrainingSettings(**{field: value})


def test_swept_collision_between_waypoints_is_penalized():
    row = _example()
    # Vehicle and obstacle centres are separated at interval endpoints but
    # cross between the two predictions. This must not be a waypoint-only loss.
    moving = Obstacle(((-1.0, 0.0), (1.5, 0.5), (10.0, 0.0),
                       (10.0, 0.0), (10.0, 0.0)), 0.12)
    scene = replace(row.context, obstacles=(moving,))
    row = FlowExample(scene, row.guidance, row.target, row.group_id)
    model = _model(row)
    target = model.normalize(torch.as_tensor(row.target[None], dtype=torch.float32),
                             [row.context])
    geometry = prepare_loss_geometry(
        model, (row,), target, footprint_radius=0.15,
        clearance_margin_m=0.12, focus_sigma_m=0.5,
    )
    focus, barrier = path_geometry_losses(
        model, target, target, geometry, torch.tensor([True]),
        clearance_margin_m=0.12,
    )
    assert focus == 0
    assert barrier > 0
