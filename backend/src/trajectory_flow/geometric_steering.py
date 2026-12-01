"""H1: interpolate with a rotated, same-initialization frozen safe field."""

import numpy as np
import torch

from backend.src.trajectory_flow.geometric_support import transport_coefficients
from backend.src.trajectory_flow.trajectory_signatures import TracedSample, run_signature_sampling


class _TransportedField:
    def __init__(self, model, anchor_context, anchor_guidance, anchor_initial,
                 rotation, strength):
        self.model = model
        self.target_mean, self.codec = model.target_mean, model.codec
        self.scale = model.target_scale
        self.anchor_context = model.encode(anchor_context)
        self.anchor_guidance = anchor_guidance
        self.anchor_initial = anchor_initial
        self.rotation = rotation
        self.strength = strength
        self.delta = None

    def assert_frozen(self):
        self.model.assert_frozen()

    def encode(self, observation):
        return self.model.encode(observation)

    def initialize(self, context, rng, warm):
        initial = self.model.initialize(context, rng, warm)
        self.delta = initial[4:] - transport_coefficients(
            self.anchor_initial[4:], self.target_mean, self.scale, self.rotation)
        return initial

    def baseline(self, x, t):
        return self.model.baseline(x, t)

    def decode(self, x):
        return self.model.decode(x)

    def drift(self, x, t, context, guidance):
        if self.strength == 0:
            return self.model.drift(x, t, context, guidance)
        # T_t(z_a) = A(z_a) + (1-t) delta. Pull query state back to the
        # anchor, evaluate the frozen field, and push the velocity forward.
        residual = transport_coefficients(x[4:] - (1 - t) * self.delta,
                                          self.target_mean, self.scale, self.rotation.T)
        anchor_x = torch.cat((self.anchor_initial[:4], residual))
        velocity = self.model.drift(anchor_x, t, self.anchor_context, self.anchor_guidance)
        transported = transport_coefficients(velocity[4:], self.target_mean, self.scale,
                                             self.rotation, derivative=True) - self.delta
        target = torch.cat((torch.zeros_like(x[:4]), transported))
        if self.strength == 1:
            return target
        return torch.lerp(self.model.drift(x, t, context, guidance), target, self.strength)


def run_geometric_steering(model, context, guidance: str, anchor_context,
                           anchor_guidance: str, anchor_initial: np.ndarray,
                           rotation: np.ndarray, *, seed: int, steps: int,
                           solver: str, count: int, strength: float) -> TracedSample:
    """Original query context/seed/endpoints, constant convex drift mixture."""
    rotation, initial = np.asarray(rotation, float), np.asarray(anchor_initial, float)
    if (rotation.shape != (2, 2) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(2), atol=1e-8)
            or not np.isclose(np.linalg.det(rotation), 1)
            or initial.shape != (model.codec.dimension,) or not np.isfinite(initial).all()
            or not np.isfinite(strength) or not 0 <= strength <= 1):
        raise ValueError("Invalid geometric transport")
    if strength == 0:
        return run_signature_sampling(model, context, guidance, seed=seed, steps=steps,
                                      solver=solver, count=count)
    field = _TransportedField(model, anchor_context, anchor_guidance,
                              model.target_mean.new_tensor(initial),
                              model.target_mean.new_tensor(rotation), strength)
    return run_signature_sampling(field, context, guidance, seed=seed, steps=steps,
                                  solver=solver, count=count)
