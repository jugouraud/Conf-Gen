"""Observe the existing frozen sampler at common accepted integration nodes."""

from dataclasses import dataclass

import numpy as np

from backend.src.trajectory_flow.sample import FlowSample, run_flow_sampling


def signature_nodes(steps: int, count: int) -> tuple[int, ...]:
    """Evenly spaced integer solver nodes, including t=0 and t=1."""
    if type(steps) is not int or not 1 <= steps <= 256 or (
        type(count) is not int or not 2 <= count <= min(33, steps + 1)
    ):
        raise ValueError("Require 2..min(33, steps+1) signature nodes")
    return tuple(int(i) for i in np.linspace(0, steps, count, dtype=int))


@dataclass(frozen=True)
class TracedSample:
    sample: FlowSample
    signature: np.ndarray  # (J,D), FP64 conditional-minus-null drift
    states: np.ndarray  # (J,D), accepted latent states


class _SamplerObserver:
    """Forward the nominal sampler ABI, without changing its checkpointed source.

    Heun calls drift twice per step: only its first call is at the accepted
    state. The second is an Euler predictor, NOT the next accepted state.
    The final accepted latent is supplied to decode by the real sampler.
    """

    def __init__(self, model, context, guidance, steps, solver, nodes):
        self.model, self.context, self.guidance = model, context, guidance
        self.target_mean = model.target_mean
        self.steps, self.stride = steps, 2 if solver == "heun" else 1
        self.nodes, self.calls, self.values = set(nodes), 0, []
        self.states = []

    def assert_frozen(self):
        self.model.assert_frozen()

    def encode(self, observation):
        return self.model.encode(observation)

    def initialize(self, context, rng, warm):
        return self.model.initialize(context, rng, warm)

    def _record(self, x, t, drift):
        effect = drift - self.model.baseline(x, t)
        self.values.append(effect.detach().cpu().numpy().astype(np.float64))
        self.states.append(x.detach().cpu().numpy().astype(np.float64))

    def drift(self, x, t, context, guidance):
        value = self.model.drift(x, t, context, guidance)
        step, substep = divmod(self.calls, self.stride)
        if step >= self.steps:
            raise ValueError("Sampler drift-call contract changed")
        if substep == 0:
            if not np.isclose(t, step / self.steps, rtol=0, atol=1e-12):
                raise ValueError("Sampler time grid changed")
            if step in self.nodes:
                self._record(x, t, value)
        self.calls += 1
        return value

    def decode(self, x):
        if self.calls != self.steps * self.stride:
            raise ValueError("Sampler integration-call contract changed")
        if self.steps in self.nodes:
            self._record(x, 1.0, self.model.drift(x, 1.0, self.context, self.guidance))
        return self.model.decode(x)


def run_signature_sampling(model, context, guidance: str, *, seed: int, steps: int,
                           solver: str, count: int) -> TracedSample:
    """Generate once via the original sampler; observe accepted states only."""
    if solver not in {"euler", "heun"}:
        raise ValueError("Unsupported signature sampler")
    nodes = signature_nodes(steps, count)
    observer = _SamplerObserver(model, model.encode(context), guidance, steps, solver, nodes)
    result = run_flow_sampling(observer, context, guidance, seed=seed, steps=steps, solver=solver)
    signature = np.stack(observer.values)
    states = np.stack(observer.states)
    model.assert_frozen()
    if (signature.shape != (count, model.codec.dimension) or states.shape != signature.shape
            or not np.isfinite(signature).all() or not np.isfinite(states).all()):
        raise ValueError("Invalid traced trajectory signature")
    return TracedSample(result, signature, states)
