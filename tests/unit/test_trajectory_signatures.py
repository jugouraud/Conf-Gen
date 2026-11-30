"""Accepted integration states, including Heun correction, define signatures."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.src.trajectory_flow.sample import run_flow_sampling
from backend.src.trajectory_flow.trajectory_signatures import (
    run_signature_sampling,
    signature_nodes,
)

pytestmark = pytest.mark.unit


class LinearField:
    """Deterministic field double; the real integrator is the subject under test."""

    target_mean = torch.zeros(1)
    codec = SimpleNamespace(dimension=2)

    def assert_frozen(self):
        pass

    def encode(self, context):
        return context

    def initialize(self, context, rng, warm):
        return torch.tensor(rng.standard_normal(2), dtype=torch.float32)

    def drift(self, x, t, context, guidance):
        return x + t

    def baseline(self, x, t):
        return torch.full_like(x, 0.5 * t)

    def decode(self, x):
        return x.clone()


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_observation_preserves_native_sample_and_uses_accepted_nodes(solver):
    model = LinearField()
    steps = 4
    observed = run_signature_sampling(model, None, "nominal", seed=17, steps=steps,
                                      solver=solver, count=5)
    ordinary = run_flow_sampling(model, None, "nominal", seed=17, steps=steps, solver=solver)
    np.testing.assert_array_equal(observed.sample.reference, ordinary.reference)
    x = np.random.default_rng(17).standard_normal(2).astype(np.float32)
    expected = [x.copy()]
    h = 1 / steps
    for i in range(steps):
        t = i * h
        first = x + t
        if solver == "heun":
            predictor = x + h * first
            x = x + 0.5 * h * (first + predictor + (t + h))
        else:
            x = x + h * first
        expected.append(x.copy())
    np.testing.assert_allclose(observed.states, expected, atol=5e-7, rtol=1e-6)
    np.testing.assert_allclose(observed.signature, observed.states + 0.5 * np.linspace(0, 1, 5)[:, None], atol=5e-7)
    other = run_signature_sampling(model, None, "nominal", seed=18, steps=steps,
                                   solver=solver, count=5)
    assert not np.array_equal(other.signature, observed.signature)


def test_grid_uses_exact_accepted_indices_and_includes_terminal_state():
    assert signature_nodes(32, 9) == tuple(range(0, 33, 4))
    assert signature_nodes(5, 3) == (0, 2, 5)
    with pytest.raises(ValueError, match="signature nodes"):
        signature_nodes(2, 4)


def test_multi_time_grid_does_not_depend_on_the_seed():
    model = LinearField()
    full = run_signature_sampling(model, None, "nominal", seed=17, steps=4, solver="heun", count=5)
    sparse = run_signature_sampling(model, None, "nominal", seed=17, steps=4, solver="heun", count=3)
    np.testing.assert_array_equal(sparse.states, full.states[::2])
    np.testing.assert_array_equal(sparse.signature, full.signature[::2])
