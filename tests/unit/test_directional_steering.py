"""Paired raw directions, erased retrieval and actual same-seed rollouts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.experiments.trajectory_flow.directional_selection import run_directional_selection
from backend.src.trajectory_flow.adaptive_anchors import build_anchor_bank
from backend.src.trajectory_flow.directional_steering import run_directional_steering
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling

pytestmark = pytest.mark.unit


def test_retrieval_uses_erased_midpoints_and_raw_matched_differences():
    # Context is column 0; safety shifts column 1. Pair directions differ in magnitude.
    safe = np.array([[[0., 2.]], [[2., 4.]], [[8., 3.]]])
    unsafe = np.array([[[0., -2.]], [[2., -4.]], [[8., -3.]]])
    bank = build_anchor_bank(safe, unsafe, ("s0", "s1", "s2"), ("u0", "u1", "u2"),
                             k=2, method="euclidean", rcond=1e-10,
                             extra_safe=np.array([[[0., 0.]]]), extra_safe_ids=("extra",))
    mids = bank.eraser.transform(bank.midpoints[:bank.paired_count])
    query = np.array([[0., 100.]])
    result = run_directional_selection(bank, mids, query, beta=2.)
    weights = np.array([1., np.exp(-1)]) / (1 + np.exp(-1))
    assert result.pairs == (("s0", "u0"), ("s1", "u1"))
    np.testing.assert_allclose(result.distances, [0., 2.], atol=1e-12)
    np.testing.assert_allclose(result.weights, weights)
    np.testing.assert_allclose(result.values, [[0., weights @ [4., 8.]]])
    assert run_directional_selection(bank, mids, [[1., 0.]], beta=1.).pairs == result.pairs
    with pytest.raises(ValueError):
        run_directional_selection(bank, mids, query, beta=0.)
    with pytest.raises(ValueError):
        run_directional_selection(bank, mids, query, beta=1., mode="unknown")


@pytest.mark.parametrize("beta", [.01, 100.])
def test_nearest_direction_uses_single_matched_pair_without_changing_detector_k(beta):
    safe = np.array([[[0., 2.]], [[2., 4.]], [[8., 3.]]])
    unsafe = np.array([[[0., -2.]], [[2., -4.]], [[8., -3.]]])
    bank = build_anchor_bank(safe, unsafe, ("s0", "s1", "s2"), ("u0", "u1", "u2"),
                             k=2, method="euclidean", rcond=1e-10,
                             extra_safe=np.array([[[2., 0.]]]), extra_safe_ids=("extra",))
    mids = bank.eraser.transform(bank.midpoints[:bank.paired_count])
    # A large safety component must not affect the nearest projected midpoint.
    result = run_directional_selection(bank, mids, [[2., 100.]], beta=beta, mode="nearest")
    assert result.pairs == (("s1", "u1"),)
    assert result.weights == (1.,)
    np.testing.assert_allclose(result.distances, [0.], atol=1e-12)
    np.testing.assert_array_equal(result.values, safe[1] - unsafe[1])
    assert bank.k == 2
    # Midpoint ties are resolved by frozen pair order, exactly as weighted retrieval.
    tie = run_directional_selection(bank, mids, [[1., 0.]], beta=beta, mode="nearest")
    assert tie.pairs == (("s0", "u0"),)
    weighted = run_directional_selection(bank, mids, [[2., 100.]], beta=2.)
    assert weighted.pairs[0] == result.pairs[0]
    assert len(weighted.pairs) == 2
    assert not np.array_equal(weighted.values, result.values)


class Field:
    codec = SimpleNamespace(dimension=5)
    target_mean = torch.zeros(1)

    def assert_frozen(self):
        pass

    def encode(self, context):
        return context

    def initialize(self, context, rng, warm):
        return torch.tensor([*context, rng.standard_normal()], dtype=torch.float32)

    def drift(self, x, t, context, guidance):
        return torch.cat((torch.zeros_like(x[:4]), x[4:] * .25 + context[0]))

    def baseline(self, x, t):
        return torch.zeros_like(x)

    def decode(self, x):
        return x.clone()


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_same_seed_actual_signatures_and_nonuniform_solver_nodes(solver):
    model = Field()
    context = (1., 2., 3., 4.)
    args = dict(seed=17, steps=5, solver=solver, count=4)
    nominal = run_signature_sampling(model, context, "nominal", **args)
    # The actual times are [0, .2, .6, 1], not equally spaced.
    direction = np.zeros((4, 5))
    direction[:, -1] = [0., .2, .6, 1.]
    zero = run_directional_steering(model, context, "nominal", direction, strength=0., **args)
    full = run_directional_steering(model, context, "nominal", direction, strength=1., **args)
    np.testing.assert_array_equal(zero.states, nominal.states)
    np.testing.assert_array_equal(zero.signature, nominal.signature)
    np.testing.assert_array_equal(full.states[0], nominal.states[0])
    np.testing.assert_array_equal(full.states[:, :4], nominal.states[:, :4])
    np.testing.assert_allclose(full.signature[:, -1], .25 * full.states[:, -1] + 1 + direction[:, -1], atol=1e-6)
    assert full.states[-1, -1] > nominal.states[-1, -1]
    assert not np.allclose(full.signature, nominal.signature + direction)
    # Independent scalar recurrence checks interpolation at every solver evaluation.
    x = float(nominal.states[0, -1])
    for i in range(5):
        t = i / 5
        v = .25 * x + 1 + t
        x += .2 * v if solver == "euler" else .1 * (v + .25 * (x + .2 * v) + 1 + t + .2)
    assert full.states[-1, -1] == pytest.approx(x, abs=2e-6)
    direction[0, 0] = 1.
    with pytest.raises(ValueError, match="endpoint"):
        run_directional_steering(model, context, "nominal", direction, strength=1., **args)


def test_eligible_retrieval_excludes_closest_ineligible_pair():
    safe = np.array([[[0., 2.]], [[2., 4.]], [[8., 3.]]])
    unsafe = np.array([[[0., -2.]], [[2., -4.]], [[8., -3.]]])
    bank = build_anchor_bank(safe, unsafe, ("s0", "s1", "s2"), ("u0", "u1", "u2"),
                             k=2, method="euclidean", rcond=1e-10)
    mids = bank.eraser.transform(bank.midpoints)
    eligible = np.array([False, True, False])
    for mode in ("nearest", "weighted"):
        result = run_directional_selection(bank, mids, [[0., 100.]], beta=1.,
                                           mode=mode, eligible=eligible)
        assert result.pairs == (("s1", "u1"),)
        assert result.weights == (1.,)
    with pytest.raises(ValueError, match="eligible"):
        run_directional_selection(bank, mids, [[0., 100.]], beta=1., eligible=eligible & False)
