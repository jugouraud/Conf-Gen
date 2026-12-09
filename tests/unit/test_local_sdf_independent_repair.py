"""Analytic field exercises real signature, sampling and physical checks."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.experiments.local_sdf_independent.repair_cohort import (
    run_independent_repair,
)
from backend.experiments.local_sdf_safety.safety_dataset_config import SafetySettings
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig
from backend.src.trajectory_flow.sample import run_flow_sampling


class AnalyticField:
    target_mean = torch.zeros(1)

    def __init__(self):
        self.draws = 0

    def assert_frozen(self):
        pass

    def encode(self, context):
        return context

    def initialize(self, context, rng, warm):
        self.draws += 1
        return torch.tensor([0., 0., 8., 0., rng.uniform(-.001, .001)])

    def baseline(self, x, t):
        return torch.zeros_like(x)

    def drift(self, x, t, context, guidance):
        value = torch.zeros_like(x)
        value[-1] = context
        return value

    def decode(self, x):
        u = torch.linspace(0., 1., 33)
        return torch.stack((8*u, x[-1]*64*u**3*(1-u)**3), dim=1)


@pytest.mark.parametrize('radius,speed,r_safe,gate_strength,minimum,draws', [
    (.6, 1., .81, .75, .5, 7),   # Stronger steering removes the collision.
    (1.5, 1., .81, None, .5, 7), # All five still collide.
    (.6, 2., .81, None, .5, 7),  # Clearance improves, but the initial velocity is wrong.
    (.6, 1., .34, .8, 1., 5),   # .75 rejected; .8 is the smallest accepted strength.
    (.6, 1., .2, .9, 1., 4),    # .75 and .8 rejected; minimum and full reuse one draw.
    (.6, 1., .1, 1., 1., 3),    # Only full strength passes; duplicate sampling is avoided.
])
def test_strength_ablation_uses_same_seed_and_rejects_physical_failures(
        tmp_path, radius, speed, r_safe, gate_strength, minimum, draws):
    model = AnalyticField()
    scene = SimpleNamespace(geometry_id='g', speed=speed, goal=np.array([8., 0.]),
                            polygon=np.array([[-2., -3.], [10., -3.], [10., 3.], [-2., 3.]]),
                            circles=np.array([[4., 0., radius]]))
    # Loose kinematic limits isolate the repair policy; collision checks are real.
    vehicle = SimpleNamespace(footprint_radius=.25, integration_margin=.002, wheelbase=.5,
                              state_lower=(-30., -20., -3.14, 0., -.9), state_upper=(30., 20., 3.14, 10., .9),
                              input_lower=(-10., -10.), input_upper=(10., 10.), max_acceleration=10.,
                              max_speed=10., max_steering=.9, max_steering_rate=10.)
    config = SimpleNamespace(dataset=SimpleNamespace(horizon=32, dt=.25, minimum_progress=5., minimum_speed=.1),
                             vehicle=vehicle, grid=SimpleNamespace(x_min=-3., x_max=13., y_min=-6., y_max=6.))
    safety = SimpleNamespace(steps=8, solver='heun', position_tolerance=.02, velocity_tolerance=.3,
                             steering_tolerance=.15, clearance_substeps=8)
    args = dict(seed=42, steps=safety.steps, solver=safety.solver)
    path = run_flow_sampling(model, 0., 'nominal', **args).reference
    _, original = run_generated_path_validation(path, scene, config, safety)
    assert original['label'] == 'unsafe'
    generation = SimpleNamespace(scene_id='s', scene=scene, seed=42, path=path, report=original)
    target = np.array([[0., 0., 0., 0., -1.6]])

    def score(g, signature):
        return SimpleNamespace(safe=float(np.linalg.norm(signature-target)),
                               unsafe=float(np.linalg.norm(signature)), nearest_safe=0)

    detector = SimpleNamespace(model=model, config=config, states=np.zeros((1, 5)), times=np.array([.5]),
                               safe=SimpleNamespace(signatures=target[None], contexts=(-1.6,), ids=('a',)),
                               context=lambda g: 0., score=score)
    query = np.zeros_like(target)
    scored = [SimpleNamespace(generation=generation, signature=query, scores=score(generation, query))]
    rules = {'r_safe': r_safe, 'r_unsafe': .6}
    report = run_independent_repair(scored, detector, rules, safety, tmp_path,
                                    intervals=4, strength_ablation=True)
    comparison = report['strength_ablation']
    baseline = json.loads((tmp_path / 'repairs.jsonl').read_text())
    assert baseline['selected_schedule']['integrated_strength'] == minimum
    assert comparison['minimum']['unsafe_to_safe_n'] == int(minimum == 1.)
    assert comparison['strength_075']['signature_accepted_n'] == int(minimum != 1.)
    # Original generation + one replay + distinct accepted candidates only.
    assert model.draws == draws
    for policy, strength, accepted in [('strength_080', .8, r_safe >= .32),
                                       ('strength_090', .9, r_safe >= .16)]:
        row = json.loads((tmp_path / 'repair_ablation' / policy / 'repairs.jsonl').read_text())
        assert comparison[policy]['signature_accepted_n'] == int(accepted)
        if accepted:
            assert row['selected_schedule']['integrated_strength'] == strength
            assert row['seed'] == 42 and row['anchor_ids'] == ['a']
        else:
            assert row['status'] == 'no_accepted_schedule'
            assert row['repaired_trajectory'] is None
    assert comparison['strength_100']['signature_accepted_n'] == 1
    gate = json.loads((tmp_path / 'repair_ablation/physical_gate/repairs.jsonl').read_text())
    assert gate['seed'] == 42 and gate['anchor_ids'] == ['a']
    assert comparison['physical_gate']['any_signature_accepted_n'] == 1
    if gate_strength is None:
        assert gate['status'] == 'no_physical_candidate'
        assert gate['repaired_trajectory'] is None and gate['selected_schedule'] is None
        assert comparison['physical_gate']['no_physical_candidate_n'] == 1
        assert comparison['physical_gate']['unsafe_to_feasible_safe_n'] == 0
        if speed == 2.:
            assert comparison['strength_075']['unsafe_to_safe_n'] == 1
            assert comparison['strength_075']['unsafe_to_feasible_safe_n'] == 0
    else:
        assert gate['selected_schedule']['integrated_strength'] == gate_strength
        policy = f'strength_{round(gate_strength * 100):03d}'
        fixed = json.loads((tmp_path / 'repair_ablation' / policy / 'repairs.jsonl').read_text())
        assert gate == fixed and gate['repaired']['dynamic_feasible']
        assert comparison['physical_gate']['unsafe_to_feasible_safe_n'] == 1
        np.testing.assert_array_equal(np.asarray(gate['repaired_trajectory'])[[0, -1]], path[[0, -1]])
    # Baseline CLI behavior and artifact shape remain the same without the flag.
    plain = tmp_path / 'baseline'
    plain.mkdir()
    plain_report = run_independent_repair(scored, detector, rules, safety, plain, intervals=4)
    assert plain_report == comparison['minimum']
    assert (plain / 'repairs.jsonl').read_bytes() == (tmp_path / 'repairs.jsonl').read_bytes()
    assert not (plain / 'repair_ablation').exists()


@pytest.mark.parametrize('strength,r_safe,accepted', [
    (0., .81, False), (.625, .81, True), (.9, .81, True), (1., .1, True), (.9, .1, False),
])
def test_fixed_strength_has_no_search_or_fallback(tmp_path, strength, r_safe, accepted):
    model = AnalyticField()
    scene = SimpleNamespace(geometry_id='g', speed=1., goal=np.array([8., 0.]),
                            polygon=np.array([[-2., -3.], [10., -3.], [10., 3.], [-2., 3.]]),
                            circles=np.array([[4., 0., .6]]))
    config, safety = LocalDatasetConfig(), SafetySettings(steps=8)
    path = run_flow_sampling(model, 0., 'nominal', seed=42, steps=safety.steps,
                             solver=safety.solver).reference
    _, original = run_generated_path_validation(path, scene, config, safety)
    assert original['label'] == 'unsafe'
    generation = SimpleNamespace(scene_id='s', scene=scene, seed=42, path=path, report=original)
    target = np.array([[0., 0., 0., 0., -1.6]])

    def score(g, signature):
        return SimpleNamespace(safe=float(np.linalg.norm(signature-target)),
                               unsafe=float(np.linalg.norm(signature)), nearest_safe=0)

    detector = SimpleNamespace(model=model, config=config, states=np.zeros((1, 5)), times=np.array([.5]),
                               safe=SimpleNamespace(signatures=target[None], contexts=(-1.6,), ids=('a',)),
                               context=lambda g: 0., score=score)
    query = np.zeros_like(target)
    scored = [SimpleNamespace(generation=generation, signature=query, scores=score(generation, query))]
    report = run_independent_repair(scored, detector, {'r_safe': r_safe, 'r_unsafe': .6}, safety, tmp_path,
                                    intervals=4, fixed_strength=strength)
    row = json.loads((tmp_path / 'repairs.jsonl').read_text())
    assert not (tmp_path / 'repair_ablation').exists()
    assert report['signature_accepted_n'] == int(accepted)
    if accepted:
        assert row['selected_schedule']['integrated_strength'] == pytest.approx(strength)
        assert row['seed'] == 42 and row['anchor_ids'] == ['a'] and model.draws == 3
    else:
        assert row['status'] == 'no_accepted_schedule' and row['repaired_trajectory'] is None
        assert model.draws == 1


@pytest.mark.parametrize('strength', [-.01, 1.01, float('nan'), float('inf'), -float('inf')])
def test_invalid_fixed_strength_is_rejected_before_repair(tmp_path, strength):
    with pytest.raises(ValueError, match=r'finite and in \[0, 1\]'):
        run_independent_repair([], None, None, None, tmp_path, intervals=4, fixed_strength=strength)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('strength', ['-0.01', '1.01', 'nan', 'inf', '-inf'])
def test_cli_rejects_invalid_final_strength_before_loading_inputs(tmp_path, strength, capsys):
    from backend.experiments.local_sdf_independent.pipeline import main

    with pytest.raises(SystemExit) as error:
        main(['--training-dataset', str(tmp_path / 'data'), '--checkpoint', str(tmp_path / 'model'),
              '--output', str(tmp_path / 'output'), '--sha256', 'unused', f'--final-strength={strength}'])
    assert error.value.code == 2
    assert 'finite and in [0, 1]' in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
