"""Batch independent constant-strength rollouts; do not change checkpoint ABI."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from backend.src.trajectory_flow.mixed_steering import SteeringAnchor
from backend.src.trajectory_flow.prepared_flow import (
    PreparedCondition,
    null_condition,
    prepared_drift,
)
from backend.src.trajectory_flow.trajectory_signatures import signature_nodes


@dataclass(frozen=True)
class MixedBatch:
    terminal: torch.Tensor
    signatures: np.ndarray


@torch.inference_mode()
def run_batched_mixed_steering(model, context, guidance: str, anchor: SteeringAnchor,
                               *, seed: int, steps: int, solver: str, count: int,
                               strengths: tuple[float, ...], mode: str,
                               check_deadline: Callable[[], None],
                               query_condition: PreparedCondition | None = None,
                               anchor_condition: PreparedCondition | None = None) -> MixedBatch:
    """One batched field call per stage for nominal and anchor branches.

    Use public drift_batch (no checkpointed source edits). Only accepted-node
    baseline evaluations are batched across strengths and times. Decode only the
    selected terminal state in the caller. FP32 batch roundoff can differ from
    scalar rollouts; the online engine verifies its selected result in scalar
    mode and records this policy. No predictor-state signatures.
    """
    if (solver not in {'euler', 'heun'} or mode not in {'literal', 'transported'}
            or not 1 <= len(strengths) <= 32 or not np.isfinite(strengths).all()
            or min(strengths) < 0 or max(strengths) > 1):
        raise ValueError('Invalid mixed batch')
    nodes = set(signature_nodes(steps, count))
    model.assert_frozen()
    context = model.encode(context)
    initial = model.initialize(context, np.random.default_rng(seed), None)
    n = len(strengths)
    x = initial.expand(n, -1).clone()
    delta = initial[4:] - anchor.initial[4:]
    weights = x.new_tensor(strengths)[:, None]
    if (query_condition is None) != (anchor_condition is None):
        raise ValueError("Both prepared conditions are required")
    combined = None if query_condition is None else PreparedCondition(
        torch.cat((query_condition.scene.expand(n, -1), anchor_condition.scene.expand(n, -1))),
        torch.cat((query_condition.guidance.expand(n, -1), anchor_condition.guidance.expand(n, -1))),
    )
    contexts = [context] * n + [anchor.context] * n
    names = [guidance] * n + [anchor.guidance] * n
    states, drifts, times = [], [], []

    def velocity(value, t):
        ax = value.clone()
        ax[:, :4] = anchor.initial[:4]
        if mode == 'transported':
            ax[:, 4:] -= (1 - t) * delta
        z = torch.cat((value, ax), dim=0)
        moment = z.new_full((2 * n, 1), t)
        value = (model.drift_batch(z, moment, contexts, names) if combined is None
                 else prepared_drift(model, z, moment, combined))
        original, safe = value.split(n)
        if mode == 'transported':
            safe[:, 4:] -= delta
        return (1 - weights) * original + weights * safe

    h = 1.0 / steps
    for i in range(steps):
        check_deadline()
        t = i * h
        first = velocity(x, t)
        if i in nodes:
            states.append(x)
            drifts.append(first)
            times.append(t)
        if solver == 'heun':
            second = velocity(x + h * first, min(1.0, t + h))
            x = x + 0.5 * h * (first + second)
        else:
            x = x + h * first
    check_deadline()
    states.append(x)
    drifts.append(velocity(x, 1.0))
    times.append(1.0)
    # Existing public drift_batch supports classifier-free dropout; this is the
    # same null conditioning as baseline. Batch all null evaluations once.
    flat = torch.stack(states).reshape(-1, x.shape[-1])
    moment = flat.new_tensor(times).repeat_interleave(n)[:, None]
    null = (model.drift_batch(flat, moment, [context] * len(flat), [guidance] * len(flat),
                             drop_mask=torch.ones(len(flat), dtype=torch.bool, device=x.device))
            if combined is None else prepared_drift(model, flat, moment, null_condition(model)))
    effects = (torch.stack(drifts) - null.reshape(count, n, -1)).transpose(0, 1)
    signatures = effects.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(signatures).all() or not bool(torch.isfinite(x).all()):
        raise ValueError('Nonfinite mixed batch')
    check_deadline()
    model.assert_frozen()
    return MixedBatch(x, signatures)
