"""Regression of the actual Euler/Heun sampler's affine transport invariant."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.src.trajectory_flow.geometric_steering import run_geometric_steering
from backend.src.trajectory_flow.geometric_support import transport_coefficients
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling


class LinearField:
    """Fast deterministic frozen collaborator; real solver is not mocked."""

    def __init__(self):
        self.target_mean = torch.tensor([[1., -2.]], dtype=torch.float64)
        self.target_scale = torch.tensor([[2., 5.]], dtype=torch.float64)
        self.codec = SimpleNamespace(dimension=6)

    def assert_frozen(self):
        pass

    def encode(self, context):
        return context

    def initialize(self, context, rng, warm):
        return self.target_mean.new_tensor([*context, *rng.standard_normal(2)])

    def drift(self, x, t, context, guidance):
        return torch.cat((torch.zeros_like(x[:4]), .3 * x[4:] + x.new_tensor([.1, t])))

    def baseline(self, x, t):
        return torch.zeros_like(x)

    def decode(self, x):
        return x.reshape(3, 2)


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_same_seed_and_rotated_terminal_invariant(solver):
    model = LinearField()
    query, anchor = (10., 0., 10., 4.), (0., 0., 4., 0.)
    rotation = np.array([[0., 1.], [-1., 0.]])
    options = dict(steps=8, count=3, solver=solver)
    original = run_signature_sampling(model, query, "left", seed=5, **options)
    reference = run_signature_sampling(model, anchor, "left", seed=12, **options)
    zero = run_geometric_steering(model, query, "left", anchor, "left",
                     reference.states[0], rotation, seed=5, strength=0, **options)
    full = run_geometric_steering(model, query, "left", anchor, "left",
                     reference.states[0], rotation, seed=5, strength=1, **options)
    np.testing.assert_array_equal(zero.states, original.states)
    np.testing.assert_array_equal(full.states[0], original.states[0])
    np.testing.assert_array_equal(full.states[:, :4], np.broadcast_to(query, (3, 4)))
    expected = transport_coefficients(torch.from_numpy(reference.states[-1, 4:]),
                    model.target_mean, model.target_scale, torch.from_numpy(rotation))
    np.testing.assert_allclose(full.states[-1, 4:], expected.numpy(), atol=1e-12, rtol=0)
