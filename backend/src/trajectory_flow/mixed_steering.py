"""Same-seed mixed drift sampling, with endpoint-preserving anchor transport."""

from dataclasses import dataclass

import numpy as np
import torch

from backend.src.trajectory_flow.trajectory_signatures import (
    TracedSample,
    run_signature_sampling,
)


@dataclass(frozen=True)
class SteeringAnchor:
    sample_id: str
    context: object
    guidance: str
    seed: int
    initial: torch.Tensor
    terminal: torch.Tensor


class _MixedField:
    """Sampler-compatible field; only the spline residual is transported.

    For delta=q0-a0, T_t(x)=x-(1-t)delta and
    b_a^q(x,t)=b_a(T_t(x),t)-delta on residual coordinates.
    Endpoint metadata always belongs to the query on the integrated path.
    """

    def __init__(self, model, anchor: SteeringAnchor, strength: float, mode: str):
        self.model, self.anchor = model, anchor
        self.strength, self.mode = strength, mode
        self.target_mean, self.codec = model.target_mean, model.codec
        self.delta = None

    def assert_frozen(self):
        self.model.assert_frozen()

    def encode(self, observation):
        return self.model.encode(observation)

    def initialize(self, context, rng, warm):
        x = self.model.initialize(context, rng, warm)
        self.delta = x[4:] - self.anchor.initial[4:]
        return x

    def baseline(self, x, t):
        return self.model.baseline(x, t)

    def decode(self, x):
        return self.model.decode(x)

    def drift(self, x, t, context, guidance):
        if self.strength == 0:
            return self.model.drift(x, t, context, guidance)
        # Evaluate an actual frozen conditional drift, not an interpolated
        # signature or a velocity from a historical physical path.
        anchor_x = torch.cat((self.anchor.initial[:4], x[4:]))
        if self.mode == "transported":
            anchor_x = torch.cat((anchor_x[:4], x[4:] - (1.0 - t) * self.delta))
        value = self.model.drift(anchor_x, t, self.anchor.context, self.anchor.guidance)
        if self.mode == "transported":
            value = torch.cat((torch.zeros_like(value[:4]), value[4:] - self.delta))
        if self.strength == 1:
            return value
        nominal = self.model.drift(x, t, context, guidance)
        return (1.0 - self.strength) * nominal + self.strength * value


def run_mixed_steering(model, context, guidance: str, anchor: SteeringAnchor, *,
                       seed: int, steps: int, solver: str, count: int,
                       strength: float, mode: str = "transported") -> TracedSample:
    """Integrate one constant schedule with the original seed and time grid.

    Literal mode evaluates b_a on the same residual coordinates as b_c.
    Transported mode additionally aligns distinct reference initializations.
    At full strength the latter reproduces the anchor's final residual (up to
    solver roundoff), decoded with the query's physical endpoint metadata.
    """
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Steering strength must be in [0,1]")
    if mode not in {"literal", "transported"}:
        raise ValueError("Unknown anchor field mode")
    for state in (anchor.initial, anchor.terminal):
        if (state.shape != (model.codec.dimension,) or not bool(torch.isfinite(state).all())
                or state.device != model.target_mean.device or state.dtype != model.target_mean.dtype):
            raise ValueError("Anchor state incompatible with frozen model")
    field = _MixedField(model, anchor, strength, mode)
    return run_signature_sampling(field, context, guidance, seed=seed, steps=steps,
                                  solver=solver, count=count)
