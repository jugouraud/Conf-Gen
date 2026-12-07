"""Training-only derivative matching and bicycle penalties on physical XY nodes.

Dense derivative samples are a differentiable surrogate, not the validator's
conservative Bernstein certificate. No collision geometry enters this module.
"""

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from backend.src.trajectory_flow.local_dataset_config import LocalDatasetConfig

PENALTY_NAMES = ("speed", "acceleration", "steering", "steering_rate",
                 "total_acceleration", "forward_speed", "initial_velocity", "initial_steering")

DERIVATIVE_NAMES = ("velocity_matching", "acceleration_matching", "jerk_matching")


def violation(value: torch.Tensor, bound: float) -> torch.Tensor:
    return torch.relu(value.abs() / bound - 1).square()


class DynamicLoss:
    """Fixed physical derivative operators; all path-dependent work stays in Torch."""

    def __init__(self, config: LocalDatasetConfig, *, device: torch.device,
                 velocity_tolerance: float, steering_tolerance: float):
        self.config = config
        self.velocity_tolerance = velocity_tolerance
        self.steering_tolerance = steering_tolerance
        data = config.dataset
        times = np.arange(data.horizon + 1) * data.dt
        spline = CubicSpline(times, np.eye(len(times)), axis=0)
        # Include both sides of every knot: cubic jerk is discontinuous there.
        samples = (times[:-1, None] + data.dt * np.linspace(0, 1, config.vehicle.substeps + 1)).ravel()
        samples = np.where(np.isin(samples, times[1:]), np.nextafter(samples, -np.inf), samples)
        samples = np.sort(np.r_[samples, times])
        self.operators = tuple(torch.tensor(spline(samples, order), dtype=torch.float64,
                                            device=device) for order in (1, 2, 3))

    def derivatives(self, path: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Double precision protects cancellation in high-order physical derivatives.
        velocity, acceleration, jerk = (operator @ path.double() for operator in self.operators)
        speed2 = velocity.square().sum(-1)
        speed = torch.linalg.vector_norm(velocity, dim=-1)
        denominator = speed2.clamp_min(1e-12)
        dot = (velocity * acceleration).sum(-1)
        cross = velocity[..., 0] * acceleration[..., 1] - velocity[..., 1] * acceleration[..., 0]
        cross_jerk = velocity[..., 0] * jerk[..., 1] - velocity[..., 1] * jerk[..., 0]
        curvature = cross / denominator.pow(1.5)
        curvature_rate = (cross_jerk * speed2 - 3 * cross * dot) / denominator.pow(2.5)
        wheelbase = self.config.vehicle.wheelbase
        steering = torch.atan(wheelbase * curvature)
        rate = wheelbase * curvature_rate / (1 + (wheelbase * curvature).square())
        return speed, dot / denominator.sqrt(), steering, rate, velocity, acceleration

    def penalties(self, path: torch.Tensor, initial_speed: torch.Tensor,
                  peak_weight: float) -> tuple[torch.Tensor, ...]:
        speed, acceleration, steering, rate, velocity, vector_acc = self.derivatives(path)
        vehicle = self.config.vehicle
        max_acc = min(vehicle.max_acceleration, -vehicle.input_lower[0], vehicle.input_upper[0])
        max_steer = min(vehicle.max_steering, -vehicle.state_lower[4], vehicle.state_upper[4])
        max_rate = min(vehicle.max_steering_rate, -vehicle.input_lower[1], vehicle.input_upper[1])
        minimum = max(self.config.dataset.minimum_speed, vehicle.state_lower[3])
        initial = torch.stack((initial_speed, torch.zeros_like(initial_speed)), -1)
        values = (
            violation(speed, min(vehicle.max_speed, vehicle.state_upper[3])),
            violation(acceleration, max_acc), violation(steering, max_steer), violation(rate, max_rate),
            violation(torch.linalg.vector_norm(vector_acc, dim=-1), max_acc),
            # Do not mask low-speed points. The forward component supplies a
            # useful gradient even at a stationary or backwards path.
            torch.relu(1 - speed / minimum).square() + torch.relu(1 - velocity[..., 0] / minimum).square(),
            violation(torch.linalg.vector_norm(velocity[:, :1] - initial[:, None], dim=-1),
                      self.velocity_tolerance),
            violation(steering[:, :1], self.steering_tolerance),
        )
        return tuple((value.mean(1) + peak_weight * value.amax(1)).mean() for value in values)

    def matching_penalties(self, path: torch.Tensor, reference: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Mean squared vector derivative errors, without curvature divisions.

        Physical scales are speed, acceleration and acceleration/dt; the last
        is a reference scale, not a hard vehicle jerk limit.
        """
        vehicle = self.config.vehicle
        speed = min(vehicle.max_speed, vehicle.state_upper[3])
        acc = min(vehicle.max_acceleration, -vehicle.input_lower[0], vehicle.input_upper[0])
        scales = (speed, acc, acc / self.config.dataset.dt)
        error = path.double() - reference.double()
        return tuple(((operator @ error / scale).square().sum(-1)).mean()
                     for operator, scale in zip(self.operators, scales, strict=True))

    def __call__(self, model, clean, target, geometry, rows, settings):
        # Reuse the existing affine decoder and fit-only normalization exactly.
        # Endpoints are fixed by the flow; target + decoded coefficient delta
        # includes its baseline and mean without calling the detached decoder.
        delta = (clean[:, 4:] - target[:, 4:]).reshape(-1, model.codec.knots, 2) * model.target_scale
        path = geometry.decoded_targets + torch.einsum("hk,bkc->bhc", geometry.basis, delta)
        if settings.dynamic_objective == "derivative_matching":
            # Compare with original expert nodes, not their potentially lossy
            # projection into the reduced basis. No curvature division or max.
            reference = torch.as_tensor(np.stack([row.target for row in rows]),
                                        device=path.device, dtype=torch.float64)
            penalties = self.matching_penalties(path, reference)
        else:
            initial = path.new_tensor([row.context.features[0] for row in rows])
            penalties = self.penalties(path, initial, settings.dynamic_peak_weight)
        total = sum(getattr(settings, "dynamic_" + name + "_weight") * value
                    for name, value in zip(settings.dynamic_penalty_names, penalties, strict=True))
        return total, penalties
