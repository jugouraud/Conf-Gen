"""Common-state contrasts preserve the query and use the actual solver state."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.src.trajectory_flow.common_state_steering import (
    CommonStateCorrection,
    run_common_state_steering,
)
from backend.src.trajectory_flow.trajectory_signatures import run_signature_sampling

pytestmark = pytest.mark.unit


class Field:
    codec = SimpleNamespace(dimension=5)
    target_mean = torch.zeros(1)
    guidance = {"nominal": 0., "left": 1., "right": -1.}

    def assert_frozen(self):
        pass

    def encode(self, context):
        return context

    def initialize(self, context, rng, warm):
        return torch.tensor([*context, rng.standard_normal()], dtype=torch.float32)

    def baseline(self, x, t):
        return torch.zeros_like(x)

    def decode(self, x):
        return x.clone()

    def drift(self, x, t, context, guidance):
        value = .25 * x[4:] + context[0] + self.guidance[guidance] * (x[4:] + t)
        return torch.cat((torch.zeros_like(x[:4]), value))

    def drift_batch(self, x, t, contexts, names):
        return torch.stack([self.drift(state, float(time[0]), ctx, name)
                            for state, time, ctx, name in zip(x, t, contexts, names, strict=True)])


@pytest.mark.parametrize("solver", ["euler", "heun"])
@pytest.mark.parametrize("weights,names,coefficient", [((1.,), ("left",), 1.),
    ((.75, .25), ("left", "right"), .5)])
def test_actual_state_contrast_cancels_context_terms_and_preserves_seed(solver, weights, names, coefficient):
    model = Field()
    context = (1., 2., 3., 4.)
    references = ((10., 20., 30., 40.), (-5., 8., 9., 10.))[:len(weights)]
    correction = CommonStateCorrection(references, names, weights)
    args = dict(seed=17, steps=5, solver=solver, count=4)
    nominal = run_signature_sampling(model, context, "nominal", **args)
    zero = run_common_state_steering(model, context, "nominal", correction, strength=0., **args)
    full = run_common_state_steering(model, context, "nominal", correction, strength=1., **args)
    np.testing.assert_array_equal(zero.states, nominal.states)
    np.testing.assert_array_equal(zero.signature, nominal.signature)
    np.testing.assert_array_equal(full.states[0], nominal.states[0])
    np.testing.assert_array_equal(full.states[:, :4], nominal.states[:, :4])
    times = np.array([0., .2, .6, 1.])
    np.testing.assert_allclose(full.signature[:, -1],
        (.25 + coefficient) * full.states[:, -1] + 1 + coefficient * times, atol=2e-6)
    x = float(nominal.states[0, -1])
    for i in range(5):
        t = i / 5
        v = (.25 + coefficient) * x + 1 + coefficient * t
        if solver == "heun":
            predicted = x + .2 * v
            v = .5 * (v + (.25 + coefficient) * predicted + 1 + coefficient * (t + .2))
        x += .2 * v
    assert full.states[-1, -1] == pytest.approx(x, abs=3e-6)


@pytest.mark.parametrize("names,weights", [(('nominal',), (1.,)), (('left',), (.5,)),
                                             (('left',), (float('nan'),))])
def test_rejects_invalid_contrast(names, weights):
    context = (1., 2., 3., 4.)
    with pytest.raises(ValueError, match="Invalid common-state"):
        run_common_state_steering(Field(), context, "nominal",
            CommonStateCorrection((context,), names, weights), seed=17, steps=5,
            solver="euler", count=4, strength=1.)


class ContextDependentField(Field):
    def drift(self, x, t, context, guidance):
        value = .25 * x[4:] + context[0] + self.guidance[guidance] * context[0] * (x[4:] + t)
        return torch.cat((torch.zeros_like(x[:4]), value))


@pytest.mark.parametrize("solver", ["euler", "heun"])
@pytest.mark.parametrize("weights,names,coefficient", [((1.,), ("left",), 1.),
    ((.75, .25), ("left", "right"), .5)])
def test_query_context_changes_only_contrast_context(solver, weights, names, coefficient):
    model = ContextDependentField()
    context = (2., 2., 3., 4.)
    references = ((10., 20., 30., 40.), (10., 8., 9., 10.))[:len(weights)]
    correction = CommonStateCorrection(references, names, weights)
    args = dict(seed=17, steps=5, solver=solver, count=4)
    nominal = run_signature_sampling(model, context, "right", **args)
    zero = run_common_state_steering(model, context, "right", correction,
                                     strength=0., evaluation_context="query", **args)
    reference = run_common_state_steering(model, context, "right", correction,
                                          strength=.5, **args)
    query = run_common_state_steering(model, context, "right", correction,
                                      strength=.5, evaluation_context="query", **args)
    np.testing.assert_array_equal(zero.states, nominal.states)
    np.testing.assert_array_equal(zero.signature, nominal.signature)
    np.testing.assert_array_equal(query.states[0], nominal.states[0])
    np.testing.assert_array_equal(query.states[:, :4], nominal.states[:, :4])
    assert correction.contexts == references
    times = np.array([0., .2, .6, 1.])
    # Original query guidance is right, not nominal. Only the added contrast
    # uses the transferred left/right weights, evaluated in the query scene.
    expected = .25 * query.states[:, -1] + 2 + (-2 + coefficient) * (query.states[:, -1] + times)
    np.testing.assert_allclose(query.signature[:, -1], expected, atol=3e-6)
    assert not np.allclose(query.states[-1], reference.states[-1])
    if len(weights) == 1:
        guided = run_signature_sampling(model, context, "left", **args)
        full = run_common_state_steering(model, context, "nominal", correction,
                                         strength=1., evaluation_context="query", **args)
        np.testing.assert_allclose(full.states, guided.states, atol=3e-6, rtol=1e-6)
        np.testing.assert_allclose(full.signature, guided.signature, atol=3e-6, rtol=1e-6)


def test_rejects_unknown_evaluation_context_even_at_zero_strength():
    context = (1., 2., 3., 4.)
    with pytest.raises(ValueError, match="evaluation context"):
        run_common_state_steering(Field(), context, "nominal",
            CommonStateCorrection((context,), ("left",), (1.,)), seed=17,
            steps=5, solver="euler", count=4, strength=0., evaluation_context="unknown")
