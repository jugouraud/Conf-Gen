"""H1: integrate state-dependent, matched-context guidance contrasts."""

from dataclasses import dataclass, replace

import numpy as np
import torch

from backend.src.control.contracts import Context
from backend.src.trajectory_flow.trajectory_signatures import TracedSample, run_signature_sampling


@dataclass(frozen=True)
class CommonStateCorrection:
    contexts: tuple[Context, ...]
    safe_guidance: tuple[str, ...]
    weights: tuple[float, ...]


class _CommonStateField:
    def __init__(self, model, correction: CommonStateCorrection, strength: float):
        self.model, self.strength = model, strength
        self.target_mean, self.codec = model.target_mean, model.codec
        self.n = len(correction.weights)
        contexts = tuple(model.encode(c) for c in correction.contexts)
        self.contexts = contexts + contexts
        self.names = correction.safe_guidance + ("nominal",) * self.n
        self.weights = self.target_mean.new_tensor(correction.weights)

    def assert_frozen(self):
        self.model.assert_frozen()

    def encode(self, observation):
        return self.model.encode(observation)

    def initialize(self, context, rng, warm):
        return self.model.initialize(context, rng, warm)

    def baseline(self, x, t):
        return self.model.baseline(x, t)

    def decode(self, x):
        return self.model.decode(x)

    def drift(self, x, t, context, guidance):
        nominal = self.model.drift(x, t, context, guidance)
        # Each contrast sees exactly the same current state, time and selected
        # evaluation context. The common NULL response cancels analytically.
        states = x.expand(2 * self.n, -1)
        times = x.new_full((2 * self.n, 1), t)
        values = self.model.drift_batch(states, times, self.contexts, self.names)
        direction = self.weights @ (values[:self.n] - values[self.n:])
        if not bool(torch.isfinite(direction).all()) or bool((direction[:4] != 0).any()):
            raise ValueError("Invalid common-state drift or endpoint correction")
        return nominal + self.strength * direction


def run_common_state_steering(model, context: Context, guidance: str,
                              correction: CommonStateCorrection, *, seed: int,
                              steps: int, solver: str, count: int,
                              strength: float, evaluation_context: str = "reference") -> TracedSample:
    """Evaluate contrasts on actual solver states, including Heun predictors.

    The query mode transfers only retrieved guidance names and weights, not
    reference scenes. Both terms still use the same state, time and context.
    """
    if evaluation_context not in {"reference", "query"}:
        raise ValueError("Unknown common-state evaluation context")
    weights = np.asarray(correction.weights, dtype=np.float64)
    if (not np.isfinite(strength) or not 0 <= strength <= 1
            or weights.ndim != 1 or not 1 <= len(weights) <= 10_000
            or len(correction.contexts) != len(weights)
            or len(correction.safe_guidance) != len(weights)
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1., rtol=0, atol=1e-12)
            or "nominal" not in model.guidance
            or any(name == "nominal" or name not in model.guidance for name in correction.safe_guidance)):
        raise ValueError("Invalid common-state correction or strength")
    if strength == 0:
        return run_signature_sampling(model, context, guidance, seed=seed, steps=steps,
                                      solver=solver, count=count)
    if evaluation_context == "query":
        correction = replace(correction, contexts=(context,) * len(weights))
    field = _CommonStateField(model, correction, strength)
    return run_signature_sampling(field, context, guidance, seed=seed, steps=steps,
                                  solver=solver, count=count)
