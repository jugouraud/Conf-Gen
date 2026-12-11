"""Independent context retrieval: no paired ordering or outcome information."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.experiments.local_sdf_independent.score_context import (
    ClassBank,
    context_features,
    run_context_scoring,
)


def bank(label, x, values):
    features = np.zeros((len(x), 8))
    features[:, 5] = x
    signatures = np.asarray(values, dtype=float).reshape(-1, 1, 1)
    return ClassBank(tuple(f'{label}-{i}' for i in range(len(x))), tuple(None for _ in x), features, signatures)


def test_context_filter_excludes_signature_match_from_far_scene():
    safe = bank('s', [8., .3, .5], [0., 4., 2.])
    unsafe = bank('u', [.1, .2], [.1, .2])
    result = run_context_scoring(np.zeros(8), np.zeros((1, 1)), safe, unsafe, 2)
    assert result.safe_indices == (1, 2)
    assert result.unsafe_indices == (0, 1)
    assert result.safe == 2. and result.unsafe == .1
    assert result.nearest_safe == 2
    # Steering changes signature scores but cannot change context retrieval.
    repaired = run_context_scoring(np.zeros(8), np.array([[2.]]), safe, unsafe, 2)
    assert repaired.safe_indices == result.safe_indices
    assert repaired.unsafe_indices == result.unsafe_indices
    assert repaired.safe == 0. and repaired.unsafe == pytest.approx(1.8)


def test_context_ties_stable_and_banks_can_have_different_sizes():
    safe = bank('s', [1., -1., 5.], [3., 0., 0.])
    unsafe = bank('u', [.1], [1.])
    result = run_context_scoring(np.zeros(8), np.zeros((1, 1)), safe, unsafe, 1)
    assert result.safe_indices == (0,) and result.unsafe_indices == (0,)
    assert result.safe == 3.
    with pytest.raises(ValueError, match='bank or context K'):
        run_context_scoring(np.zeros(8), np.zeros((1, 1)), safe, unsafe, 2)


def test_signature_distance_uses_frobenius_over_sqrt_probe_count():
    safe = bank('s', [0.], [0.])
    unsafe = bank('u', [0.], [0.])
    safe = ClassBank(safe.ids, safe.contexts, safe.features, np.ones((1, 2, 2)))
    unsafe = ClassBank(unsafe.ids, unsafe.contexts, unsafe.features, np.zeros((1, 2, 2)))
    result = run_context_scoring(np.zeros(8), np.zeros((2, 2)), safe, unsafe, 1)
    assert result.safe == pytest.approx(np.sqrt(2)) and result.unsafe == 0.


@pytest.mark.parametrize('axis', [3, 4])  # goal y, road-centre y
def test_context_retrieval_respects_lateral_endpoints(axis):
    safe = bank('s', [0., 0.], [0., 2.])
    unsafe = bank('u', [0.], [1.])
    safe.features[:, axis] = [-.5, .5]
    query = np.zeros(8)
    query[axis] = .5
    result = run_context_scoring(query, np.zeros((1, 1)), safe, unsafe, 1)
    assert result.safe_indices == (1,)
    assert result.safe == 2.


def test_asymmetric_knn_preserves_safe_repair_target_and_filters_unsafe():
    safe = bank('s', [.1, .2, .3], [4., 2., 1.])
    unsafe = bank('u', [.1, .2], [3., 0.])
    result = run_context_scoring(np.zeros(8), np.zeros((1, 1)), safe, unsafe, 3, k_unsafe=1)
    assert result.safe_indices == (0, 1, 2) and result.unsafe_indices == (0,)
    assert result.safe == 1. and result.unsafe == 3. and result.nearest_safe == 2
    repaired = run_context_scoring(np.zeros(8), np.ones((1, 1)), safe, unsafe, 3, k_unsafe=1)
    assert repaired.safe_indices == result.safe_indices and repaired.unsafe_indices == result.unsafe_indices
    assert repaired.safe == 0. and repaired.unsafe == 2.
    with pytest.raises(ValueError, match='bank or context K'):
        run_context_scoring(np.zeros(8), np.zeros((1, 1)), safe, unsafe, 3, k_unsafe=3)


def test_mixed_context_scores_clear_and_obstacle_in_joint_bank():
    polygon = np.array([[-2., -2.], [10., 2.]])
    clear = SimpleNamespace(goal=np.array([8., 0.]), speed=1., polygon=polygon, circles=np.empty((0, 3)))
    obstacle = SimpleNamespace(goal=clear.goal, speed=1., polygon=polygon, circles=np.array([[4., 0., .5]]))
    a, b = (context_features(s, include_clear=True) for s in (clear, obstacle))
    assert a.shape == b.shape == (9,)
    np.testing.assert_array_equal(a[-4:], [0., 0., 0., 0.])
    np.testing.assert_array_equal(b[-4:], [4., 0., .5, 1.])
    safe = ClassBank(('clear', 'obstacle'), (None, None), np.stack([a, b]), np.array([[[2.]], [[1.]]]))
    unsafe = ClassBank(('collision',), (None,), b[None], np.array([[[0.]]]))
    result = run_context_scoring(a, np.array([[2.]]), safe, unsafe, 1, include_clear=True)
    assert result.safe_indices == (0,) and result.unsafe_indices == (0,)
    assert result.safe == 0. and result.unsafe == 2.
