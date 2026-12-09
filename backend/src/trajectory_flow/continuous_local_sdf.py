"""Opt-in moving-vehicle spline coordinates for straight, aligned local scenes.

The immutable header is [initial_speed_mps, reserved_zero, goal_x_m, goal_y_m].
The ego origin and initial heading/steering are zero. Both drift branches retain
four immutable coordinates; mixing changes only normalized residuals.
"""

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
import torch
from scipy.interpolate import CubicSpline

from backend.src.control.contracts import Context
from backend.src.trajectory_flow.local_sdf_model import (
    LocalSDFRepresentation, SDFArchitecture, SDFTrajectoryFlowModel,
)


@dataclass(frozen=True)
class ContinuousSDFArchitecture(SDFArchitecture):
    boundary_mode: str = "continuous"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.boundary_mode != "continuous" or self.knots > self.horizon - 3:
            raise ValueError("Continuous spline needs at least three spare physical nodes")


class ContinuousSDFRepresentation(LocalSDFRepresentation):
    """Affine constrained decoder in the validator's not-a-knot cubic basis.

    Initial XY, velocity, lateral acceleration and final XY are hard equalities.
    No terminal derivative is prescribed. Smoothness is a fixed basis prior,
    not a certificate of speed, curvature, steering-rate or clearance bounds.
    """

    def __init__(self, horizon: int, knots: int, dt: float) -> None:
        if not 1 <= knots <= horizon - 3 or not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid continuous spline geometry")
        super().__init__(horizon, knots)
        self.dt = float(dt)
        self.phase = np.linspace(0., 1., horizon + 1)
        identity = np.eye(horizon + 1)
        cubic = CubicSpline(np.arange(horizon + 1), identity, axis=0)
        common = np.stack((identity[0], identity[-1], cubic(0., 1)))
        lateral = np.vstack((common, cubic(0., 2)))
        third = np.diff(identity, n=3, axis=0)
        # Match the existing beta=10 node-smoothing metric. Factor only once.
        metric = identity + 10. * (third.T @ third)
        smooth_basis = np.linalg.solve(metric, self.basis)
        self.constraints = (common, lateral)
        self.responses = tuple(self._response(metric, a) for a in self.constraints)
        bases = []
        for a, response in zip(self.constraints, self.responses, strict=True):
            projected = smooth_basis - response @ (a @ smooth_basis)
            if np.linalg.matrix_rank(projected) != knots:
                raise ValueError("Rank-deficient continuous spline basis")
            bases.append(projected)
        self.basis = bases[0]  # Legacy FM geometry preparation; geometry losses disabled.
        self.axis_bases = tuple(bases)
        self.axis_projectors = tuple(np.linalg.pinv(b) for b in bases)
        for values in (*self.constraints, *self.responses, *self.axis_bases,
                       *self.axis_projectors, self.phase):
            values.setflags(write=False)

    @staticmethod
    def _response(metric: np.ndarray, a: np.ndarray) -> np.ndarray:
        response = np.linalg.solve(metric, a.T)
        return np.linalg.solve(a @ response, response.T).T

    def _base(self, speed: float, goal: np.ndarray) -> np.ndarray:
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError("Continuous reference requires positive initial speed")
        u = self.phase
        distance = speed * self.horizon * self.dt
        base = np.column_stack((distance*u + (goal[0]-distance)*u**2,
                                goal[1]*(10*u**3-15*u**4+6*u**5)))
        targets = (np.array([0., goal[0], speed*self.dt]),
                   np.array([0., goal[1], 0., 0.]))
        for axis, (a, response, target) in enumerate(zip(
                self.constraints, self.responses, targets, strict=True)):
            base[:, axis] += response @ (target - a @ base[:, axis])
        return base

    def encode(self, targets: np.ndarray, contexts: Sequence[Context], *,
               check_endpoints: bool = True) -> np.ndarray:
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (len(contexts), self.horizon + 1, 2) or not np.isfinite(targets).all():
            raise ValueError("Invalid spline training target shape or values")
        result = np.empty((len(contexts), self.dimension), dtype=np.float64)
        for i, (target, c) in enumerate(zip(targets, contexts, strict=True)):
            goal = np.asarray(c.goal, dtype=np.float64)
            if (tuple(c.state) != (0., 0.) or c.features[1] != 0.
                    or c.horizon != self.horizon or not np.isclose(c.dt, self.dt, rtol=0, atol=1e-12)):
                raise ValueError("Continuous spline requires aligned local context")
            if check_endpoints and (np.linalg.norm(target[0]) > 1e-4
                                    or np.linalg.norm(target[-1]-goal) > 1e-2):
                raise ValueError("Training target disagrees with conditioned endpoints")
            speed = c.features[0]
            residual = target - self._base(speed, goal)
            coefficients = np.column_stack([p @ residual[:, axis]
                                            for axis, p in enumerate(self.axis_projectors)])
            result[i] = np.r_[speed, 0., goal, coefficients.ravel()]
        return result

    def decode(self, latents: np.ndarray) -> np.ndarray:
        latents = np.asarray(latents, dtype=np.float64)
        if (latents.ndim != 2 or latents.shape[1] != self.dimension
                or not np.isfinite(latents).all() or np.any(latents[:, 1] != 0)):
            raise ValueError("Invalid spline latent shape or values")
        paths = np.empty((len(latents), self.horizon+1, 2), dtype=np.float64)
        for i, latent in enumerate(latents):
            goal = latent[2:4]
            coefficients = latent[4:].reshape(self.knots, 2)
            paths[i] = self._base(latent[0], goal) + np.column_stack([
                b @ coefficients[:, axis] for axis, b in enumerate(self.axis_bases)])
            paths[i, 0], paths[i, -1] = 0., goal
        return paths


class ContinuousSDFTrajectoryFlowModel(SDFTrajectoryFlowModel):
    """Same network width and immutable-header ABI; new latent semantics."""

    def __init__(self, architecture: ContinuousSDFArchitecture, guidance, *,
                 revision: str = "untrained-continuous-sdf-flow-v1") -> None:
        super().__init__(architecture, guidance, revision=revision)
        self.codec = ContinuousSDFRepresentation(architecture.horizon, architecture.knots,
                                                 architecture.dt)

    def initialize(self, c: Context, rng: np.random.Generator,
                   warm: torch.Tensor | None) -> torch.Tensor:
        latent = super().initialize(c, rng, warm)
        latent[0] = c.features[0]
        return latent

    def decode(self, x_final: torch.Tensor) -> torch.Tensor:
        # Keep the exact cubic equalities at float64 node precision. The learned
        # normalized coordinates and all drift evaluations remain float32.
        flat = x_final.reshape(-1, self.codec.dimension).to(torch.float64)
        coefficients = flat[:, 4:].reshape(-1, self.codec.knots, 2)
        physical = coefficients * self.target_scale + self.target_mean
        latent = torch.cat((flat[:, :4], physical.flatten(1)), dim=1)
        paths = self.codec.decode(latent.detach().cpu().numpy())
        return torch.as_tensor(paths, device=x_final.device).reshape(
            *x_final.shape[:-1], self.architecture.horizon+1, 2)
