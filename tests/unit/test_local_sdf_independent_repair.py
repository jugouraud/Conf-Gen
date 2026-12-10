"""Analytic field exercises real signature, sampling and physical checks."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.experiments.local_sdf_independent.repair_cohort import (
    run_independent_repair,
)
from backend.experiments.local_sdf_safety.validate_generated_path import (
    run_generated_path_validation,
)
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


@pytest.mark.parametrize('radius,speed,r_safe,r_unsafe,minimum,safe,feasible', [
    (.6, 1., .81, .6, .5, False, True),  # A stronger repair could clear, but must not be tried.
    (.6, 1., .34, .6, 1., True, True),
    (1.5, 1., .1, .6, 1., False, True),
    (.6, 2., .1, .6, 1., True, False),
    (.6, 1., .81, 1.7, None, False, False),  # No accepted schedule.
])
def test_minimum_strength_never_retries_physical_failures(
        tmp_path, radius, speed, r_safe, r_unsafe, minimum, safe, feasible):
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
    rules = {'r_safe': r_safe, 'r_unsafe': r_unsafe}
    report = run_independent_repair(scored, detector, rules, safety, tmp_path, intervals=4)
    row = json.loads((tmp_path / 'repairs.jsonl').read_text())
    assert not (tmp_path / 'repair_ablation').exists()
    assert report['signature_accepted_n'] == int(minimum is not None)
    assert row['seed'] == 42 and row['anchor_ids'] == ['a']
    if minimum is None:
        assert row['status'] == 'no_accepted_schedule'
        assert row['selected_schedule'] is None and row['repaired_trajectory'] is None
        assert model.draws == 1
    else:
        assert row['selected_schedule']['integrated_strength'] == minimum
        assert row['status'] == 'signature_accepted'
        assert (row['repaired']['label'] == 'safe') == safe
        assert row['repaired']['dynamic_feasible'] == feasible
        assert report['unsafe_to_feasible_safe_n'] == int(safe and feasible)
        # Original draw + one replay + one corrected draw, even if unsafe.
        assert model.draws == 3
        np.testing.assert_array_equal(np.asarray(row['repaired_trajectory'])[[0, -1]], path[[0, -1]])


@pytest.mark.parametrize('flag', ['--strength-ablation', '--final-strength=.9'])
def test_cli_rejects_removed_strength_modes(tmp_path, flag, capsys):
    from backend.experiments.local_sdf_independent.pipeline import main

    with pytest.raises(SystemExit) as error:
        main(['--training-dataset', str(tmp_path / 'data'), '--checkpoint', str(tmp_path / 'model'),
              '--output', str(tmp_path / 'output'), '--sha256', 'unused', flag])
    assert error.value.code == 2
    assert 'unrecognized arguments' in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
