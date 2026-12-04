"""Exercise model-independent mathematics without a dataset or checkpoint."""

import numpy as np
import pytest

from backend.src.codre.build_steering_schedules import build_constant_steering_schedule
from backend.src.codre.calibrate_thresholds import calculate_conformal_cutoff, upper_score_quantile
from backend.src.codre.evaluate_signatures import evaluate_probe_response
from backend.src.codre.measure_signature_distances import signature_distances
from backend.src.codre.repair_signatures import choose_accepted_schedule, mix_signatures
from backend.src.codre.score_anchor_distances import joint_flags

pytestmark = pytest.mark.unit


def test_probe_responses_accept_arbitrary_latent_shape_and_isolate_field_inputs():
    states = np.arange(12.0).reshape(2, 2, 3)
    original = states.copy()
    times = np.array([0.0, 1.0])

    def conditional(x, t):
        x += 2 + t
        return x

    result = evaluate_probe_response(states, times, conditional, lambda x, t: x)
    np.testing.assert_array_equal(states, original)
    np.testing.assert_array_equal(result, np.stack([np.full((2, 3), 2), np.full((2, 3), 3)]))
    assert result.dtype == np.float64
    np.testing.assert_allclose(signature_distances(result, np.stack([result, result + 1])), [0, np.sqrt(6)])


def test_quantile_retains_policy_specific_empty_and_infinite_score_contracts():
    assert upper_score_quantile([], 0.2) == np.inf
    assert upper_score_quantile([1, 2, np.inf], 0.25) == np.inf
    assert calculate_conformal_cutoff([4, 1, 3, 2], 0.4) == 3
    with pytest.raises(ValueError, match="calibration scores"):
        calculate_conformal_cutoff([], 0.2)


def test_finite_repair_selects_minimum_cost_and_preserves_closed_unsafe_boundary():
    nominal = np.array([[4.0], [4.0]])
    anchor = np.zeros_like(nominal)
    times = np.array([0.0, 1.0])
    schedules = [build_constant_steering_schedule(s, str(s)) for s in (1, 0.5, 0.75)]

    def score(signature):
        value = float(signature.mean())
        return joint_flags(value, 4 - value, 2, 2)

    choice = choose_accepted_schedule(nominal, anchor, times, schedules, score, lambda flags: not any(flags))
    assert choice is not None
    schedule, flags = choice
    assert schedule.integrate_strength() == 0.75
    assert flags == (False, False)
    assert score(mix_signatures(nominal, anchor, times, schedules[1])) == (False, True)
    assert choose_accepted_schedule(nominal, anchor, times, schedules[1:2], score, lambda flags: not any(flags)) is None


def test_legacy_and_canonical_anchor_modules_share_identity():
    from backend.src.codre import select_anchors
    from backend.src.trajectory_flow import adaptive_anchors

    assert adaptive_anchors is select_anchors
