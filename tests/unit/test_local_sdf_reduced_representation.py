"""Regression coverage for reduced coordinates and stable derivative matching."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.interpolate import CubicSpline

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import run_generated_path_validation
from backend.src.trajectory_flow.data import FlowExample
from backend.src.trajectory_flow.dynamic_loss import DynamicLoss
from backend.src.trajectory_flow.focused_loss import prepare_loss_geometry
from backend.src.trajectory_flow.generate_local_scenes import EgoFrame, LocalScene
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.local_sdf_model import (
    NOMINAL_GUIDANCE,
    LocalSDFRepresentation,
    SDFArchitecture,
    SDFTrajectoryFlowModel,
    make_local_context,
)
from backend.src.trajectory_flow.representation import SplineRepresentation
from backend.src.trajectory_flow.train import TrainingSettings, _batch_loss


def example():
    config = LocalDatasetConfig()
    u = np.linspace(0., 1., 33)
    p = np.column_stack((8*u, 10*u**3 - 15*u**4 + 6*u**5 + 0.7*64*u**3*(1-u)**3))
    context = make_local_context("test", p[-1], 1., np.zeros((config.grid.rows, config.grid.cols)),
                                 config.grid, 32, .25)
    return config, context, p


@pytest.mark.parametrize("knots", [8, 12, 31])
def test_reconstruction_preserves_endpoints_and_initial_forward_velocity(knots):
    config, context, p = example()
    codec = LocalSDFRepresentation(32, knots)
    latent = codec.encode(p[None], [context])
    q = codec.decode(latent)[0]
    assert latent.shape == (1, 4 + 2*knots) and q.shape == (33, 2)
    np.testing.assert_array_equal(q[[0, -1]], p[[0, -1]])
    assert np.max(np.linalg.norm(q-p, axis=1)) < .02
    spline = CubicSpline(np.arange(33)*.25, q, axis=0)
    assert np.linalg.norm(spline(0., 1) - [1., 0.]) < .15
    scene = LocalScene(EgoFrame((0., 0.), 0.), np.array([[-2., -3.], [10., -3.], [10., 3.], [-2., 3.]]),
                       np.empty((0, 3)), p[-1], 1., "clear", "test", 0)
    _, report = run_generated_path_validation(q, scene, config, SafetySettings())
    assert report["label"] == "safe" and report["dynamic_feasible"]
    if knots == 31:
        old = SplineRepresentation(32, 31, None)
        np.testing.assert_array_equal(codec.basis, old.basis)
        np.testing.assert_array_equal(codec.projector, old.projector)


def test_reduced_model_gradient_and_delayed_loss():
    config, context, p = example()
    arch = SDFArchitecture(horizon=32, dt=.25, knots=8, width=32, depth=1, context_width=16)
    model = SDFTrajectoryFlowModel(arch, NOMINAL_GUIDANCE)
    rows = (FlowExample(context, "nominal", p, "test", None),)
    model.set_normalization(p[None], [context])
    x1 = model.normalize(torch.tensor(p)[None], [context])
    assert x1.shape == (1, 20) and model.decode(x1).shape == (1, 33, 2)
    geometry = prepare_loss_geometry(model, rows, x1, footprint_radius=.25,
                                     clearance_margin_m=.12, focus_sigma_m=.5)
    safety = SafetySettings()
    dynamics = DynamicLoss(config, device=torch.device("cpu"), velocity_tolerance=safety.velocity_tolerance,
                           steering_tolerance=safety.steering_tolerance)
    settings = TrainingSettings(epochs=2, dynamic_weight=.01, dynamic_start_epoch=1,
                                dynamic_objective="derivative_matching")
    fm = _batch_loss(model, rows, x1, geometry, torch.Generator().manual_seed(3),
                     replace(settings, dynamic_weight=0.), training=True)
    delayed = _batch_loss(model, rows, x1, geometry, torch.Generator().manual_seed(3),
                          settings, training=True, dynamics=dynamics, dynamic_scale=0.)
    assert all(torch.equal(a, b) for a, b in zip(fm, delayed[:6], strict=True))
    assert all(float(v) == 0. for v in delayed[6:])
    active = _batch_loss(model, rows, x1, geometry, torch.Generator().manual_seed(3),
                         settings, training=True, dynamics=dynamics)
    assert len(active) == 10 and active[0] > fm[0]
    active[6].backward()
    grads = [param.grad for param in model.parameters() if param.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max() > 0 for g in grads)


def test_matching_loss_has_finite_gradient_at_zero_speed_and_detects_oscillation():
    config = LocalDatasetConfig()
    loss = DynamicLoss(config, device=torch.device("cpu"), velocity_tolerance=.3, steering_tolerance=.15)
    t = torch.arange(33, dtype=torch.float64)*.25
    reference = torch.stack((t, torch.zeros_like(t)), -1)[None]
    assert all(float(v) == 0 for v in loss.matching_penalties(reference, reference))
    rest = torch.zeros_like(reference, requires_grad=True)
    total = sum(loss.matching_penalties(rest, reference))
    total.backward()
    assert torch.isfinite(rest.grad).all() and rest.grad.abs().max() > 0
    oscillatory = reference.clone()
    oscillatory[0, 16, 1] = .05
    assert loss.matching_penalties(oscillatory, reference)[2] > 0


@pytest.mark.parametrize("kwargs", [{"knots": 0}, {"knots": 32}])
def test_invalid_knot_count(kwargs):
    with pytest.raises(ValueError):
        SDFArchitecture(horizon=32, **kwargs)


@pytest.mark.parametrize("kwargs", [{"dynamic_objective": "unknown"}, {"dynamic_start_epoch": -1},
                                    {"epochs": 1, "dynamic_start_epoch": 1, "dynamic_weight": .01}])
def test_invalid_dynamic_matching_configuration(kwargs):
    with pytest.raises(ValueError):
        TrainingSettings(**kwargs)
