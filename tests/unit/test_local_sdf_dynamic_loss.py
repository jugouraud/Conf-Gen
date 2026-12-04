from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.interpolate import CubicSpline

from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.experiments.local_sdf_training.compare_objectives import derivative_metrics
from backend.src.trajectory_flow.data import FlowExample
from backend.src.trajectory_flow.dynamic_loss import DynamicLoss
from backend.src.trajectory_flow.focused_loss import prepare_loss_geometry
from backend.src.trajectory_flow.generate_local_scenes import EgoFrame, LocalScene
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.local_sdf_model import (
    NOMINAL_GUIDANCE,
    SDFArchitecture,
    SDFTrajectoryFlowModel,
    make_local_context,
)
from backend.src.trajectory_flow.train import TrainingSettings, _batch_loss


def setup_loss():
    config, safety = LocalDatasetConfig(), SafetySettings()
    loss = DynamicLoss(config, device=torch.device("cpu"),
                       velocity_tolerance=safety.velocity_tolerance,
                       steering_tolerance=safety.steering_tolerance)
    return config, loss


def test_physical_spline_derivatives_and_feasible_path():
    config, loss = setup_loss()
    t = np.arange(config.dataset.horizon + 1) * config.dataset.dt
    path = torch.tensor(np.column_stack((t, np.zeros_like(t))))[None]
    penalties = loss.penalties(path, torch.ones(1), 1.0)
    assert max(float(p) for p in penalties) == 0
    # Independent polynomial witness in physical seconds.
    path = torch.tensor(np.column_stack((t, .01 * t**3)))[None]
    spline = CubicSpline(t, path.numpy()[0])
    # Operators include additional dense samples; compare endpoint physics.
    speed, acc, steer, rate, velocity, vector_acc = loss.derivatives(path)
    np.testing.assert_allclose(velocity[0, 0], spline(0, 1), atol=1e-10)
    np.testing.assert_allclose(vector_acc[0, -1], spline(t[-1], 2), atol=1e-10)
    np.testing.assert_allclose(speed[0, -1], np.sqrt(1 + (.03 * t[-1]**2)**2), rtol=1e-10)
    assert torch.isfinite(torch.stack((acc, steer, rate))).all()


@pytest.mark.parametrize("scale", [0., 1e-8, 1., 20.])
def test_rest_low_speed_and_oscillation_have_finite_nonzero_gradients(scale):
    config, loss = setup_loss()
    t = torch.arange(config.dataset.horizon + 1, dtype=torch.float64) * config.dataset.dt
    path = torch.stack((t * scale, .02 * scale * torch.cos(t * 10)), -1)[None].requires_grad_()
    penalties = loss.penalties(path, torch.ones(1), 1.)
    total = sum(penalties)
    assert torch.isfinite(total) and total > 0
    total.backward()
    assert torch.isfinite(path.grad).all() and path.grad.abs().max() > 0


def test_initial_state_and_peak_penalties():
    config, loss = setup_loss()
    t = torch.arange(config.dataset.horizon + 1, dtype=torch.float64) * config.dataset.dt
    path = torch.stack((1.8 * t, .1 * t), -1)[None]
    penalties = loss.penalties(path, torch.ones(1), 0.)
    assert penalties[6] > 0  # Initial velocity includes heading mismatch.
    curved = torch.stack((t, .4 * t.square()), -1)[None]
    assert loss.penalties(curved, torch.ones(1), 0.)[7] > 0
    path[:, 15, 1] += .1
    mean = loss.penalties(path, torch.ones(1), 0.)
    peaks = loss.penalties(path, torch.ones(1), 1.)
    assert peaks[3] > 2 * mean[3]


def test_clean_latent_decode_gradients_and_zero_weight_compatibility():
    config, loss = setup_loss()
    arch = SDFArchitecture(horizon=32, dt=.25, knots=31, width=32, depth=1, context_width=16)
    model = SDFTrajectoryFlowModel(arch, NOMINAL_GUIDANCE)
    context = make_local_context("test", np.array([8., 0.]), 1.,
                                 np.zeros((config.grid.rows, config.grid.cols)), config.grid, 32, .25)
    target = np.column_stack((np.linspace(0, 8, 33), np.zeros(33)))
    rows = (FlowExample(context, "nominal", target, "test", None),)
    model.set_normalization(target[None], [context])
    latent = model.normalize(torch.tensor(target)[None], [context])
    geometry = prepare_loss_geometry(model, rows, latent, footprint_radius=.25,
                                     clearance_margin_m=.12, focus_sigma_m=.5)
    clean = (latent + torch.cat((torch.zeros(1, 4), torch.randn(1, 62) * .1), -1)).requires_grad_()
    dynamic, penalties = loss(model, clean, latent, geometry, rows, TrainingSettings())
    delta = (clean[:, 4:] - latent[:, 4:]).reshape(1, 31, 2) * model.target_scale
    path = geometry.decoded_targets + torch.einsum("hk,bkc->bhc", geometry.basis, delta)
    torch.testing.assert_close(path.detach(), model.decode(clean), atol=1e-6, rtol=1e-6)
    dynamic.backward()
    assert clean.grad[:, 4:].abs().max() > 0 and torch.isfinite(clean.grad).all()
    settings = TrainingSettings(dynamic_weight=0)
    baseline = _batch_loss(model, rows, latent, geometry, torch.Generator().manual_seed(4), settings, training=True)
    ignored = _batch_loss(model, rows, latent, geometry, torch.Generator().manual_seed(4),
                          replace(settings, dynamic_peak_weight=99), training=True, dynamics=loss)
    assert len(baseline) == 6
    for a, b in zip(baseline, ignored, strict=True):
        assert torch.equal(a, b)
    combined = _batch_loss(model, rows, latent, geometry, torch.Generator().manual_seed(4),
                           replace(settings, dynamic_weight=.01), training=True, dynamics=loss)
    assert torch.equal(baseline[1], combined[1])
    assert combined[0] > combined[1]
    model.zero_grad()
    combined[6].backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.parameters())


@pytest.mark.parametrize("kwargs", [{"dynamic_weight": float("nan")}, {"dynamic_warmup_epochs": -1},
                                    {"dynamic_steering_weight": -1}, {"dynamic_peak_weight": True}])
def test_invalid_dynamic_configuration(kwargs):
    with pytest.raises(ValueError):
        TrainingSettings(**kwargs)


def test_collision_remains_unpenalized_and_validator_metrics_are_separate():
    config, loss = setup_loss()
    t = np.arange(33) * .25
    path = np.column_stack((t, np.zeros_like(t)))
    scene = LocalScene(EgoFrame((0., 0.), 0.),
                       np.array([[-2., -3.], [10., -3.], [10., 3.], [-2., 3.]]),
                       np.array([[4., 0., .4]]), np.array([8., 0.]), 1., "detour", "test", 0)
    _, report = run_generated_path_validation(path, scene, config, SafetySettings())
    assert report["label"] == "unsafe" and report["dynamic_feasible"]
    assert sum(loss.penalties(torch.tensor(path)[None], torch.ones(1), 1.)) == 0
    flags, peaks = derivative_metrics(path, config)
    assert not any(flags.values())
    np.testing.assert_allclose(peaks, [1., 0., 0., 0.], atol=1e-8)
    path[15, 1] = .5
    flags, peaks = derivative_metrics(path, config)
    _, report = run_generated_path_validation(path, scene, config, SafetySettings())
    assert flags["steering"] and flags["steering_rate"] and not report["dynamic_feasible"]
