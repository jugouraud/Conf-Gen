"""Mixed flow endpoints, original seed, and nonmonotone joint search."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.src.trajectory_flow.mixed_steering import (
    SteeringAnchor,
    run_mixed_steering,
)
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling

pytestmark = pytest.mark.unit


class Field:
    codec = SimpleNamespace(dimension=6)
    target_mean = torch.zeros(1)

    def assert_frozen(self):
        pass

    def encode(self, context):
        return context

    def initialize(self, context, rng, warm):
        return torch.tensor([*context[:4], *rng.standard_normal(2)], dtype=torch.float32)

    def drift(self, x, t, context, guidance):
        return torch.cat((torch.zeros_like(x[:4]), 0.3 * x[4:] + context[4] * (1 + t)))

    def baseline(self, x, t):
        return torch.cat((torch.zeros_like(x[:4]), 0.1 * x[4:]))

    def decode(self, x):
        return x.clone()


@pytest.mark.parametrize("solver", ["euler", "heun"])
def test_full_transport_matches_anchor_residual_and_preserves_query_metadata(solver):
    model = Field()
    context = (1., 2., 3., 4., .5)
    reference = (5., 6., 7., 8., -.3)
    args = dict(steps=32, solver=solver, count=9)
    original = run_signature_sampling(model, context, "nominal", seed=7, **args)
    safe = run_signature_sampling(model, reference, "nominal", seed=19, **args)
    anchor = SteeringAnchor("safe", reference, "nominal", 19,
                            torch.tensor(safe.states[0], dtype=torch.float32),
                            torch.tensor(safe.states[-1], dtype=torch.float32))
    zero = run_mixed_steering(model, context, "nominal", anchor, seed=7, strength=0, **args)
    full = run_mixed_steering(model, context, "nominal", anchor, seed=7, strength=1, **args)
    mid = run_mixed_steering(model, context, "nominal", anchor, seed=7, strength=.5, **args)
    literal = run_mixed_steering(model, context, "nominal", anchor, seed=7, strength=1,
                                 mode="literal", **args)
    np.testing.assert_array_equal(zero.states, original.states)
    np.testing.assert_array_equal(zero.signature, original.signature)
    np.testing.assert_array_equal(mid.states[0], original.states[0])
    np.testing.assert_array_equal(full.states[0], original.states[0])
    np.testing.assert_allclose(full.states[-1, 4:], safe.states[-1, 4:], atol=2e-6, rtol=0)
    np.testing.assert_array_equal(full.states[:, :4], original.states[:, :4])
    assert not np.allclose(literal.states[-1, 4:], safe.states[-1, 4:])
    assert not np.allclose(mid.signature, zero.signature)
    # Full-field signature is evaluated on transported states, not copied.
    assert not np.array_equal(full.signature, safe.signature)


def test_reject_invalid_strength_and_mode():
    model = Field()
    state = torch.zeros(6)
    anchor = SteeringAnchor("safe", (0.,)*5, "nominal", 0, state, state)
    for strength, mode in ((1.1, "transported"), (-.1, "literal"), (.5, "wrong")):
        with pytest.raises(ValueError):
            run_mixed_steering(model, (0.,)*5, "nominal", anchor, seed=0,
                               steps=4, solver="euler", count=3, strength=strength, mode=mode)
