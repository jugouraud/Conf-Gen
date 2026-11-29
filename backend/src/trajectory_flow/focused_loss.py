"""Obstacle-localized geometric regularization for conditional flow matching.

The rectified-flow one-step clean estimate is x1_hat = xt + (1-t)*v_theta.
Spline residual differences decode linearly, so gradients never pass through the
NumPy inference decoder. This loss is a training heuristic, not a certificate.
"""

from dataclasses import dataclass

import numpy as np
import torch

from backend.src.trajectory_flow.data import FlowExample
from backend.src.trajectory_flow.model import TrajectoryFlowModel


@dataclass(frozen=True)
class LossGeometry:
    """Physical metres; indices are (batch, obstacle, physical step, xy)."""

    decoded_targets: torch.Tensor  # (B, H+1, 2)
    centers: torch.Tensor  # (B, O, H+1, 2)
    radii: torch.Tensor  # (B, O), obstacle + vehicle footprint in metres
    present: torch.Tensor  # (B, O), bool
    focus: torch.Tensor  # (B, H+1), in [0, 1], expert-target proximity
    basis: torch.Tensor  # (H+1, spline knots), shared across batches

    def take(self, indices: list[int]) -> "LossGeometry":
        return LossGeometry(*(getattr(self, name)[indices] for name in (
            "decoded_targets", "centers", "radii", "present", "focus"
        )), self.basis)


def prepare_loss_geometry(
    model: TrajectoryFlowModel,
    rows: tuple[FlowExample, ...],
    latents: torch.Tensor,
    *,
    footprint_radius: float,
    clearance_margin_m: float,
    focus_sigma_m: float,
) -> LossGeometry:
    """Precompute static geometries once; never use validation to fit statistics."""
    device, dtype = latents.device, latents.dtype
    with torch.no_grad():
        decoded = model.decode(latents).detach()
        count, steps = len(rows), model.architecture.horizon + 1
        maximum = max((len(row.context.obstacles) for row in rows), default=0)
        centers = torch.zeros((count, maximum, steps, 2), dtype=dtype, device=device)
        radii = torch.zeros((count, maximum), dtype=dtype, device=device)
        present = torch.zeros((count, maximum), dtype=torch.bool, device=device)
        focus = torch.zeros((count, steps), dtype=dtype, device=device)
        for i, row in enumerate(rows):
            for j, obstacle in enumerate(row.context.obstacles):
                positions = np.asarray(obstacle.centers, dtype=np.float64)
                if positions.shape != (steps, 2):
                    raise ValueError("Obstacle prediction does not match physical horizon")
                centers[i, j] = torch.as_tensor(positions, dtype=dtype, device=device)
                radii[i, j] = obstacle.radius + footprint_radius
                present[i, j] = True
            if row.context.obstacles:
                # Weight by expert trajectory proximity, not noisy predicted paths.
                target = torch.as_tensor(row.target, dtype=dtype, device=device)
                distance = torch.linalg.vector_norm(
                    target[None] - centers[i, :len(row.context.obstacles)], dim=-1
                ) - radii[i, :len(row.context.obstacles), None]
                excess = (distance.amin(dim=0) - clearance_margin_m).clamp_min(0)
                focus[i] = torch.exp(-0.5 * (excess / focus_sigma_m).square())
    basis = torch.as_tensor(model.codec.basis.copy(), dtype=dtype, device=device)
    return LossGeometry(decoded, centers, radii, present, focus, basis)


def path_geometry_losses(
    model: TrajectoryFlowModel,
    x_final: torch.Tensor,
    x1: torch.Tensor,
    geometry: LossGeometry,
    conditioned: torch.Tensor,
    *,
    clearance_margin_m: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Obstacle-local geometry on reconstructed, physically decoded XY paths.

    Endpoint-anchored track baselines cancel for two latents of the same scene.
    This makes only the spline coefficient differences differentiable.
    """
    zero = x_final.new_zeros(())
    if geometry.centers.shape[1] == 0:
        return zero, zero
    delta = ((x_final[:, 4:] - x1[:, 4:]).reshape(-1, model.codec.knots, 2)
             * model.target_scale)
    path_delta = torch.einsum("hk,bkc->bhc", geometry.basis, delta)
    estimated = geometry.decoded_targets + path_delta

    weights = geometry.focus * conditioned[:, None]
    focus = (weights * path_delta.square().sum(dim=-1)).sum() / weights.sum().clamp_min(1)

    # Relative segment geometry, matching mpc.geometry.swept_clearances.
    relative = estimated[:, None] - geometry.centers
    start = relative[:, :, :-1]
    step = relative[:, :, 1:] - start
    fraction = (-torch.sum(start * step, dim=-1)
                / torch.sum(step.square(), dim=-1).clamp_min(1e-12)).clamp(0, 1)
    closest = start + fraction[..., None] * step
    clearance = torch.linalg.vector_norm(closest, dim=-1) - geometry.radii[..., None]
    violation = (clearance_margin_m - clearance).clamp_min(0).square()

    # Avoid washing out a 2-5-interval collision over all ~96 physical steps.
    # Include model-predicted near misses even outside the expert's detour.
    near_expert = torch.maximum(
        geometry.focus[:, None, :-1], geometry.focus[:, None, 1:]
    ) > 0.25
    near_prediction = clearance.detach() <= clearance_margin_m + 0.5
    active = (geometry.present[:, :, None] & conditioned[:, None, None]
              & (near_expert | near_prediction))
    barrier = (violation * active).sum() / active.sum().clamp_min(1)
    return focus, barrier


def integrate_heun_latents(
    model: TrajectoryFlowModel,
    x0: torch.Tensor,
    rows: tuple[FlowExample, ...],
    *,
    steps: int,
) -> torch.Tensor:
    """Differentiable batched Heun integration identical to nominal sampler."""
    if not 1 <= steps <= 32 or len(rows) != len(x0):
        raise ValueError("Invalid training rollout steps or batch")
    contexts = [row.context for row in rows]
    guidance = [row.guidance for row in rows]
    x = x0
    h = 1.0 / steps
    for index in range(steps):
        first = model.drift_batch(
            x, x.new_full((len(rows), 1), index * h), contexts, guidance,
        )
        second = model.drift_batch(
            x + h * first, x.new_full((len(rows), 1), (index + 1) * h),
            contexts, guidance,
        )
        x = x + 0.5 * h * (first + second)
    return x


def rollout_losses(
    model: TrajectoryFlowModel,
    x0: torch.Tensor,
    x1: torch.Tensor,
    rows: tuple[FlowExample, ...],
    geometry: LossGeometry,
    *,
    steps: int,
    clearance_margin_m: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Obstacle-local XY error and clearance on the sampled reference."""
    final = integrate_heun_latents(model, x0, rows, steps=steps)
    return path_geometry_losses(
        model, final, x1, geometry,
        torch.ones(len(rows), dtype=torch.bool, device=x0.device),
        clearance_margin_m=clearance_margin_m,
    )


def focused_losses(
    model: TrajectoryFlowModel,
    x1: torch.Tensor,
    xt: torch.Tensor,
    t: torch.Tensor,
    prediction: torch.Tensor,
    target_velocity: torch.Tensor,
    geometry: LossGeometry,
    conditioned: torch.Tensor,
    *,
    focus_weight: float,
    clearance_weight: float,
    clearance_margin_m: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (objective, FM MSE, local path MSE [m²], swept hinge [m²])."""
    fm = (prediction[:, 4:] - target_velocity[:, 4:]).square().mean()
    zero = fm.new_zeros(())
    if (focus_weight == 0 and clearance_weight == 0) or geometry.centers.shape[1] == 0:
        return fm, fm, zero, zero

    clean_estimate = xt + (1 - t) * prediction
    focus, barrier = path_geometry_losses(
        model, clean_estimate, x1, geometry, conditioned,
        clearance_margin_m=clearance_margin_m,
    )
    return fm + focus_weight * focus + clearance_weight * barrier, fm, focus, barrier
