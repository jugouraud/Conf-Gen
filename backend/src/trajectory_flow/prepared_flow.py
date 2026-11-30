"""Prepare immutable conditioning once, using the existing frozen model ABI."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PreparedCondition:
    scene: torch.Tensor
    guidance: torch.Tensor


@torch.inference_mode()
def prepare_condition(model, context, guidance: str, initial: torch.Tensor) -> PreparedCondition:
    """Capture outputs of the public encoder modules through one normal drift.

    Only called by the single-owner engine, never concurrently on a shared
    model. Hooks are removed even on error. No model.py/sample.py hash changes.
    Check the specialized forward against the normal implementation before use.
    """
    captured = {}
    def save(name):
        def hook(_module, _args, output):
            captured[name] = output.detach().clone()
        return hook
    handles = [model.scene_net.register_forward_hook(save('scene')),
               model.guidance_net.register_forward_hook(save('guidance'))]
    try:
        expected = model.drift(initial, 0.0, context, guidance)
    finally:
        for handle in handles:
            handle.remove()
    condition = PreparedCondition(captured['scene'], captured['guidance'])
    actual = prepared_drift(model, initial[None], initial.new_zeros((1, 1)), condition)[0]
    if not torch.allclose(actual, expected, atol=1e-6, rtol=1e-6):
        raise ValueError('Prepared flow differs from checkpointed forward')
    return condition


@torch.inference_mode()
def prepared_drift(model, states: torch.Tensor, times: torch.Tensor,
                   condition: PreparedCondition) -> torch.Tensor:
    """Same flow_net input as model.drift_batch, with frozen embeddings."""
    angle = 2 * torch.pi * times
    clock = torch.cat((times, torch.sin(angle), torch.cos(angle),
                       torch.sin(2 * angle), torch.cos(2 * angle)), -1)
    n = len(states)
    features = torch.cat((states[:, 4:], clock, condition.scene.expand(n, -1),
                          condition.guidance.expand(n, -1)), -1)
    velocity = model.flow_net(features)
    return torch.cat((torch.zeros_like(states[:, :4]), velocity), -1)


def null_condition(model) -> PreparedCondition:
    return PreparedCondition(model.null_scene.detach()[None], model.null_guidance.detach()[None])
