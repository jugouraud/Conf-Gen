from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.experiments.local_sdf_repair.evaluate_repair import summarize
from backend.experiments.local_sdf_repair.repair_field import (
    RepairedField,
    accepts,
    detector_scores,
    run_plan_repair,
)
from backend.src.codre.build_steering_schedules import build_constant_steering_schedule
from backend.src.codre.select_anchors import CONFIGURATIONS, build_anchor_bank
from backend.src.trajectory_flow.sample import run_flow_sampling


class AnalyticField:
    """Test-only field: frozen endpoint coordinates plus one generated scalar."""

    target_mean = torch.zeros(1)
    codec = SimpleNamespace(dimension=5)

    def assert_frozen(self):
        pass

    def encode(self, context):
        return context

    def initialize(self, context, rng, warm):
        return torch.tensor([0., 0., 8., 0., rng.normal()], dtype=torch.float32)

    def drift(self, x, t, context, guidance):
        value = torch.zeros_like(x)
        value[-1] = context + .1*x[-1]
        return value

    def baseline(self, x, t):
        return self.drift(x, t, 0., 'nominal')

    def decode(self, x):
        return torch.stack((x[:2], torch.stack((x[2]/2, x[-1])), x[2:4]))


def fixture():
    safe = np.array([[[0., 0., 0., 0., 0.]]])
    unsafe = np.array([[[0., 0., 0., 0., 2.]]])
    bank = build_anchor_bank(safe, unsafe, ('s',), ('u',), k=1, method='euclidean', rcond=1e-10)
    inputs = SimpleNamespace(bank=bank, times=np.array([.5]), model=AnalyticField())
    detector = SimpleNamespace(inputs=inputs, safe_contexts=(0.,), unsafe_contexts=(2.,),
                               thresholds={name: {'r_safe': 1., 'r_unsafe': .5} for name in CONFIGURATIONS})
    return detector, unsafe[0]


@pytest.mark.parametrize('mode', ['mixed', 'directional_leace'])
@pytest.mark.parametrize('configuration', CONFIGURATIONS)
def test_minimum_strength_and_closed_unsafe_boundary(mode, configuration):
    detector, signature = fixture()
    correction, chosen, sweep = run_plan_repair(detector, signature, configuration, mode=mode,
                                               repair_k=1, beta=1., intervals=4, profile='constant')
    schedule, scores = chosen
    assert schedule.integrate_strength() == .5
    assert scores['accepted'] and not sweep[0]['accepted']
    assert correction.indices == (0,) and correction.weights == (1.,)
    assert not accepts(detector_scores(detector, signature, configuration), detector.thresholds[configuration])
    assert not accepts((0., .5), detector.thresholds[configuration])
    assert accepts((1., .5001), detector.thresholds[configuration])


@pytest.mark.parametrize('solver', ['euler', 'heun'])
@pytest.mark.parametrize('mode', ['mixed', 'directional_leace'])
def test_sampler_retains_seed_endpoints_and_evaluates_current_state(solver, mode):
    detector, signature = fixture()
    correction, _, _ = run_plan_repair(detector, signature, 'fixed', mode=mode, repair_k=1,
                                      beta=1., intervals=4, profile='constant')
    model = detector.inputs.model
    args = dict(seed=91, steps=8, solver=solver)
    nominal = run_flow_sampling(model, 2., 'nominal', **args).reference
    zero = run_flow_sampling(RepairedField(model, correction, build_constant_steering_schedule(0.)),
                             2., 'nominal', **args).reference
    full = run_flow_sampling(RepairedField(model, correction, build_constant_steering_schedule(1.)),
                             2., 'nominal', **args).reference
    expected = run_flow_sampling(model, 0., 'nominal', **args).reference
    np.testing.assert_array_equal(zero, nominal)
    np.testing.assert_allclose(full, expected, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(full[[0, -1]], nominal[[0, -1]])
    assert not np.array_equal(full, nominal)


def test_infeasible_schedule_is_abstention():
    detector, signature = fixture()
    detector.thresholds['fixed']['r_unsafe'] = 2.
    _, chosen, sweep = run_plan_repair(detector, signature, 'fixed', mode='mixed', repair_k=1,
                                      beta=1., intervals=4, profile='constant')
    assert chosen is None and not any(r['accepted'] for r in sweep)


def test_failures_remain_in_denominator_and_dynamic_failures_not_counted_as_feasible():
    bad = {'label': 'unsafe', 'dynamic_feasible': True}
    good = {'label': 'safe', 'dynamic_feasible': False}
    rows = [dict(flagged=True, status='no_accepted_schedule', original=bad, effective=bad),
            dict(flagged=True, status='signature_accepted', original=bad, effective=good,
                 selected_schedule={'integrated_strength': .5}, xy_rms_change_m=.2)]
    report = summarize(rows)
    assert report['unsafe_to_safe_rate'] == .5
    assert report['unsafe_to_feasible_safe_rate'] == 0.
    assert report['signature_acceptance_rate'] == .5
    assert report['effective_dynamic_failure_n'] == 1


def test_weighted_direction_uses_projected_pair_retrieval_but_raw_differences():
    from backend.experiments.local_sdf_repair.repair_field import select_correction
    from backend.src.codre.select_anchors import score_anchor_banks

    safe = np.array([[[0., 0., 0., 0., 0., 0.]], [[0., 0., 0., 0., 2., 1.]]])
    unsafe = safe + np.array([0., 0., 0., 0., 0., 2.])
    bank = build_anchor_bank(safe, unsafe, ('s0', 's1'), ('u0', 'u1'), k=1,
                             method='euclidean', rcond=1e-10)
    query = np.array([[0., 0., 0., 0., .5, 2.]])
    detector = SimpleNamespace(inputs=SimpleNamespace(bank=bank), safe_contexts=('s0', 's1'),
                               unsafe_contexts=('u0', 'u1'))
    scores = score_anchor_banks(bank, query[None])['leace']
    correction = select_correction(detector, query, scores, mode='directional_leace', repair_k=2, beta=1.)
    assert set(correction.indices) == {0, 1}
    assert correction.weights[0] > correction.weights[1] > 0
    assert sum(correction.weights) == pytest.approx(1.)
    np.testing.assert_allclose(correction.target_signature, query-np.array([0., 0., 0., 0., 0., 2.]))


def test_window_search_prefers_lower_integrated_intervention():
    detector, signature = fixture()
    _, chosen, _ = run_plan_repair(detector, signature, 'fixed', mode='mixed', repair_k=1,
                                  beta=1., intervals=4, profile='windows')
    assert chosen is not None
    assert chosen[0].integrate_strength() < .5
    assert chosen[1]['accepted']
