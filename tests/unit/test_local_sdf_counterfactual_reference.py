"""Counterfactual fields must be genuine evaluable, seed-fixed corrections."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.experiments.local_sdf_independent.counterfactual_reference import (
    contrast_safety, counterfactual_quotas, counterfactual_replay_eligible, fit_conditioning,
    integrate_embedding, pair_contrast, stress_scene_settings, strong_pair_eligible,
)
from backend.experiments.local_sdf_independent.prepare_banks import reference_geometries_valid
from backend.src.trajectory_flow.continuous_local_sdf import (
    ContinuousSDFArchitecture, ContinuousSDFTrajectoryFlowModel,
)
from backend.src.trajectory_flow.generate_local_scenes import Grid
from backend.src.trajectory_flow.local_sdf_model import NOMINAL_GUIDANCE, make_local_context


class ConstantFlow:
    """Analytic frozen field, x'=h, with immutable four-coordinate header."""

    def assert_frozen(self):
        pass

    def initialize(self, context, rng, warm):
        return torch.tensor([1., 0., 8., 0., *rng.standard_normal(2)], dtype=torch.float32)

    def scene_embedding(self, contexts):
        return torch.zeros((1, 2))

    def nominal_guidance_embedding(self, count):
        return torch.zeros((count, 2))

    def drift_from_embeddings(self, x, t, scene, guide):
        return torch.cat((torch.zeros_like(x[:, :4]), scene), dim=1)


@pytest.mark.parametrize('solver', ['euler', 'heun'])
def test_reverse_integration_and_fit_recover_same_seed(solver):
    model = ConstantFlow()
    initial = model.initialize(None, np.random.default_rng(13), None)
    target = initial + torch.tensor([0., 0., 0., 0., .75, -.5])
    settings = SimpleNamespace(steps=4, solver=solver)
    best = fit_conditioning(model, None, target, 13, settings)
    assert best is not None
    _, delta, f_rms, r_rms = best
    assert f_rms < .03 and r_rms < .03
    np.testing.assert_allclose(delta, [.75, -.5], atol=.04)
    h = torch.tensor([delta])
    guide = model.nominal_guidance_embedding(1)
    forward = integrate_embedding(model, initial, h, guide, steps=4, solver=solver)
    backward = integrate_embedding(model, target, h, guide, steps=4, solver=solver, reverse=True)
    torch.testing.assert_close(forward[:4], initial[:4])
    torch.testing.assert_close(backward[:4], initial[:4])
    torch.testing.assert_close(backward[4:], initial[4:], atol=.04, rtol=0)


def test_fitted_context_uses_real_frozen_drift_and_immutable_header():
    grid = Grid(rows=5, cols=5, resolution=1., x_min=-1., y_min=-2.)
    arch = ContinuousSDFArchitecture(horizon=8, knots=3, dt=.25, width=16,
                                     context_width=8, depth=1, grid=grid)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = ContinuousSDFTrajectoryFlowModel(arch, NOMINAL_GUIDANCE)
    model.freeze('unit-test')
    context = make_local_context('original', np.array([2., .2]), 1., np.ones((5, 5)), grid, 8, .25)
    delta = (.5,)*arch.context_width
    corrected = replace(context, episode='counterfactual', embedding_delta=delta)
    x = model.initialize(context, np.random.default_rng(3), None)
    guide = model.nominal_guidance_embedding(1)
    h = model.scene_embedding([context])
    t = x.new_full((1, 1), .4)
    expected = model.drift_from_embeddings(x[None], t, h+x.new_tensor([delta]), guide)[0]
    torch.testing.assert_close(model.drift(x, .4, corrected, 'nominal'), expected)
    assert not torch.allclose(expected, model.drift(x, .4, context, 'nominal'))
    np.testing.assert_array_equal(corrected.sdf, context.sdf)
    torch.testing.assert_close(model.initialize(corrected, np.random.default_rng(3), None), x)
    torch.testing.assert_close(expected[:4], torch.zeros(4))
    assert not any(p.requires_grad for p in model.parameters())
    with pytest.raises(ValueError, match='offset width'):
        model.encode(replace(context, embedding_delta=(1.,)))
    with pytest.raises(ValueError, match='finite scene embedding'):
        replace(context, embedding_delta=(float('nan'),))
    model.assert_frozen()


def test_only_explicit_same_scene_same_seed_pairs_may_share_reference_geometry():
    scene = SimpleNamespace(geometry_id='road')
    parent = SimpleNamespace(scene_id='u', scene=scene, seed=3, sdf=np.ones((2, 2)),
                             report={'label': 'unsafe'}, counterfactual_of=None, embedding_delta=())
    safe = SimpleNamespace(scene_id='s', scene=scene, seed=3, sdf=parent.sdf,
                           report={'label': 'safe'}, counterfactual_of='u', embedding_delta=(.5,))
    assert reference_geometries_valid([parent, safe])
    assert not reference_geometries_valid([safe])
    assert not reference_geometries_valid([parent, SimpleNamespace(**(vars(safe)|{'seed': 4}))])
    assert not reference_geometries_valid([parent, SimpleNamespace(**(vars(safe)|{'counterfactual_of': None}))])
    assert not reference_geometries_valid([parent, safe, SimpleNamespace(**(vars(safe)|{'scene_id': 's2'}))])


def test_stress_placements_preserve_endpoints_and_full_scene():
    from backend.experiments.local_sdf_independent.counterfactual_reference import STRESS_TYPES, stress_scene
    from backend.src.trajectory_flow.generate_local_scenes import EgoFrame, LocalScene

    scene = LocalScene(EgoFrame((0., 0.), 0.), np.array([[-2., -3.], [10., -3.], [10., 3.], [-2., 3.]]),
                       np.array([[4., 0., .5]]), np.array([8., .64]), 1., 'detour', 'road', -1)
    config = SimpleNamespace(vehicle=SimpleNamespace(footprint_radius=.25, integration_margin=.002))
    safety = SimpleNamespace(safe_margin=.30)
    rng = np.random.default_rng(34)
    observed = set()
    for _ in range(100):
        placed, kind = stress_scene(scene, config, safety, rng, 0., .02, 0.)
        if placed is None:
            continue
        observed.add(kind)
        assert placed.geometry_id == scene.geometry_id and placed.speed == scene.speed
        np.testing.assert_array_equal(placed.goal, scene.goal)
        np.testing.assert_array_equal(placed.polygon, scene.polygon)
        x, y, r = placed.circles[0]
        assert min(np.hypot(x, y), np.linalg.norm([x-scene.goal[0], y-scene.goal[1]])) >= r+.552
        assert .55 <= r <= .85
        assert .55 <= x/8 <= .70
        assert -.25 <= y-.01*x*x <= .25
    assert observed == set(STRESS_TYPES)
    np.testing.assert_array_equal(scene.circles, [[4., 0., .5]])


@pytest.mark.parametrize('rms,clearance,label,feasible,expected', [
    (.15, .30, 'safe', True, True),
    (.15001, .30, 'safe', True, False),
    (.15, .29999, 'safe', True, False),
    (.10, .50, 'safe', False, False),
    (.10, .50, 'unsafe', True, False),
    (float('nan'), .50, 'safe', True, False),
    (.10, float('inf'), 'safe', True, False),
    (None, .50, 'safe', True, False),
])
def test_counterfactual_acceptance_quadrant(rms, clearance, label, feasible, expected):
    report = dict(label=label, dynamic_feasible=feasible, clearance_lower_m=clearance)
    assert counterfactual_replay_eligible(report, rms, SimpleNamespace(safe_margin=.30)) == expected


def test_stress_scene_settings_leave_nominal_settings_unchanged():
    from backend.src.trajectory_flow.local_dataset_config import DatasetSettings
    original = DatasetSettings(experiment_mode='wide_detour', curvature=(.015, .03),
                               width_variation=0., heading_offset=0., extra_obstacles=0,
                               detour_radius_scale=1., include_s_bends=True, max_turn_angle_deg=45.)
    simplified = stress_scene_settings(original)
    assert simplified.curvature == (.015, .03) and not simplified.include_s_bends
    assert simplified.max_turn_angle_deg == 0. and original.max_turn_angle_deg == 45.
    assert original.include_s_bends and simplified.goal_distance == original.goal_distance


def test_reverse_direction_is_allowed_but_same_label_is_not():
    scene = SimpleNamespace(geometry_id='road')
    parent = SimpleNamespace(scene_id='s', scene=scene, seed=3, sdf=np.ones((2, 2)),
                             report={'label': 'safe'}, counterfactual_of=None, embedding_delta=())
    derived = SimpleNamespace(scene_id='u', scene=scene, seed=3, sdf=parent.sdf,
                              report={'label': 'unsafe'}, counterfactual_of='s', embedding_delta=(.5,))
    assert reference_geometries_valid([parent, derived])
    assert not reference_geometries_valid([parent, SimpleNamespace(**(vars(derived)|{'report': {'label': 'safe'}}))])


@pytest.mark.parametrize('rms,upper,dense_x,feasible,expected', [
    (.15, -.10, 4., True, True), (.151, -.10, 4., True, False),
    (.15, -.099, 4., True, False), (.15, -.10, 7., True, False),
    (.15, -.10, 4., False, False), (.15, float('nan'), 4., True, False),
])
def test_unsafe_replay_requires_witness_and_reconstruction(rms, upper, dense_x, feasible, expected):
    scene = SimpleNamespace(circles=np.array([[4., 0., .5]]))
    diagnostics = SimpleNamespace(dense=np.array([[dense_x, 0.]]), radius=.25, guard=.002)
    report = dict(label='unsafe', dynamic_feasible=feasible, clearance_upper_m=upper)
    assert counterfactual_replay_eligible(report, rms, SimpleNamespace(unsafe_margin=.1),
                                          target_label='unsafe', diagnostics=diagnostics, scene=scene) == expected


def test_full_pair_quotas_preserve_clear_fraction_without_unpaired_obstacle_rows():
    assert counterfactual_quotas(30, True, 'mixed') == {'detour': 15, 'nonblocking': 15, 'clear': 20}
    assert counterfactual_quotas(31, True, 'obstacle') == {'detour': 16, 'nonblocking': 15, 'clear': 0}


@pytest.mark.parametrize('peak,expected', [(1.49, False), (1.5, True), (1.51, True)])
def test_strong_pair_contrast_is_symmetric_with_consistent_safe_direction(peak, expected):
    unsafe = np.column_stack((np.arange(5.), np.zeros(5)))
    safe = unsafe.copy()
    safe[1:4, 1] = peak
    metrics = pair_contrast(unsafe, safe, primary_label='unsafe')
    assert metrics == pair_contrast(safe, unsafe, primary_label='safe')
    assert metrics['pair_xy_rms_m'] == pytest.approx(peak*np.sqrt(3/5))
    assert metrics['pair_max_lateral_m'] == peak
    assert metrics['dominant_lateral_correction_side'] == 1
    assert strong_pair_eligible(metrics) == expected


def test_strong_pair_rejects_local_spike_and_invalid_trajectory():
    unsafe = np.zeros((5, 2))
    safe = unsafe.copy()
    safe[2, 1] = -1.5  # Meets max lateral, but not RMS across the path.
    metrics = pair_contrast(unsafe, safe, primary_label='unsafe')
    assert metrics['dominant_lateral_correction_side'] == -1
    assert not strong_pair_eligible(metrics)
    assert not strong_pair_eligible(pair_contrast(unsafe, safe[:-1], primary_label='unsafe'))
    safe[2, 1] = np.nan
    assert not strong_pair_eligible(pair_contrast(unsafe, safe, primary_label='unsafe'))


def test_strong_margins_do_not_change_original_safety():
    from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings

    safety = SafetySettings(safe_margin=.30, unsafe_margin=.10)
    strict = contrast_safety(safety, True)
    assert contrast_safety(safety, False) is safety
    assert (safety.safe_margin, safety.unsafe_margin) == (.30, .10)
    assert (strict.safe_margin, strict.unsafe_margin) == (.50, .20)
    report = dict(label='safe', dynamic_feasible=True, clearance_lower_m=.49)
    assert counterfactual_replay_eligible(report, .15, safety)
    assert not counterfactual_replay_eligible(report, .15, strict)
    report['clearance_lower_m'] = .50
    assert counterfactual_replay_eligible(report, .15, strict)
    assert not counterfactual_replay_eligible(report, .151, strict)
    scene = SimpleNamespace(circles=np.array([[4., 0., .5]]))
    diagnostics = SimpleNamespace(dense=np.array([[4., 0.]]), radius=.25, guard=.002)
    unsafe = dict(label='unsafe', dynamic_feasible=True, clearance_upper_m=-.19)
    assert not counterfactual_replay_eligible(unsafe, .15, strict, target_label='unsafe',
                                              diagnostics=diagnostics, scene=scene)
    unsafe['clearance_upper_m'] = -.20
    assert counterfactual_replay_eligible(unsafe, .15, strict, target_label='unsafe',
                                          diagnostics=diagnostics, scene=scene)
    stricter = replace(safety, safe_margin=.60, unsafe_margin=.25)
    assert contrast_safety(stricter, True) == stricter


def test_strong_target_prefers_contrast_in_projected_space(monkeypatch):
    from backend.experiments.local_sdf_independent import counterfactual_reference as module

    class IdentityCodec:
        target_mean = torch.zeros(1)

        def normalize(self, paths, contexts):
            return paths

        def decode(self, path):
            return path

    # Hold physical eligibility constant here to isolate the ranking policy.
    # The production path continues to use the actual continuous validator.
    monkeypatch.setattr(module, 'forbidden_distance', lambda path, scene: np.full(len(path), 3.))
    monkeypatch.setattr(module, 'run_generated_path_validation', lambda *args: (
        None, dict(label='safe', dynamic_feasible=True, clearance_lower_m=1.)))
    scene = SimpleNamespace(goal=np.array([8., 0.]), speed=1.)
    config = SimpleNamespace(dataset=SimpleNamespace(horizon=32, dt=.25),
                             vehicle=SimpleNamespace(footprint_radius=.25, integration_margin=.002))
    primary = np.column_stack((np.linspace(0., 8., 33), np.zeros(33)))
    g = SimpleNamespace(scene=scene, path=primary, report={'label': 'unsafe'})
    safety = SimpleNamespace(safe_margin=.50)
    model = IdentityCodec()
    _, ordinary, _ = module._expert_target(g, None, model, config, safety, 0., 0., 'safe')
    _, strong, _ = module._expert_target(g, None, model, config, safety, 0., 0., 'safe', strong_contrast=True)
    ordinary_metrics = pair_contrast(primary, ordinary, primary_label='unsafe')
    strong_metrics = pair_contrast(primary, strong, primary_label='unsafe')
    assert strong_pair_eligible(strong_metrics)
    assert strong_metrics['pair_xy_rms_m'] > ordinary_metrics['pair_xy_rms_m']
