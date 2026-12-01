"""H1: integrate the query drift plus a time-interpolated paired correction."""

from bisect import bisect_right

import numpy as np
import torch

from backend.src.trajectory_flow.trajectory_signatures import (
    TracedSample,
    run_signature_sampling,
    signature_nodes,
)


class _DirectionalField:
    def __init__(self, model, times: tuple[float, ...], values: torch.Tensor, strength: float):
        self.model, self.times, self.values, self.strength = model, times, values, strength
        self.target_mean, self.codec = model.target_mean, model.codec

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
        right = min(max(bisect_right(self.times, t), 1), len(self.times) - 1)
        left = right - 1
        fraction = (t - self.times[left]) / (self.times[right] - self.times[left])
        correction = torch.lerp(self.values[left], self.values[right], fraction)
        return nominal + self.strength * correction


def run_directional_steering(model, context, guidance: str, correction: np.ndarray, *,
                             seed: int, steps: int, solver: str, count: int,
                             strength: float) -> TracedSample:
    """Use exact solver-node times, same initializer/context and measured signatures.

    The first four latent coordinates are immutable physical endpoint metadata.
    At lambda=1 apply the full estimated direction, not anchor replacement.
    """
    nodes = signature_nodes(steps, count)
    values = np.asarray(correction, dtype=np.float64)
    if (not np.isfinite(strength) or not 0 <= strength <= 1
            or values.shape != (count, model.codec.dimension)
            or not np.isfinite(values).all() or np.any(values[:, :4] != 0)):
        raise ValueError("Invalid directional strength, shape or endpoint correction")
    if strength == 0:
        return run_signature_sampling(model, context, guidance, seed=seed, steps=steps,
                                      solver=solver, count=count)
    tensor = torch.as_tensor(values, dtype=model.target_mean.dtype, device=model.target_mean.device)
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("Directional correction overflows model dtype")
    field = _DirectionalField(model, tuple(i / steps for i in nodes), tensor, strength)
    return run_signature_sampling(field, context, guidance, seed=seed, steps=steps,
                                  solver=solver, count=count)
