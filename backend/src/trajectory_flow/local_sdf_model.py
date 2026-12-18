"""SDF-conditioned variant of the existing endpoint-anchored flow model."""

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from torch import nn

from backend.src.control.contracts import Context
from backend.src.trajectory_flow.generate_local_scenes import Grid
from backend.src.trajectory_flow.model import (
    FlowArchitecture,
    TrajectoryFlowModel,
    ego_features,
)
from backend.src.trajectory_flow.representation import SplineRepresentation

NOMINAL_GUIDANCE = {"nominal": {"side": 0, "speed_scale": 1.0, "obstacle_index": 0}}


@dataclass(frozen=True, kw_only=True)
class LocalSDFContext(Context):
    """Local origin and heading are zero; initial steering is zero by construction.

    Legacy `features` holds (vx,vy,xmin,xmax,ymin,ymax); the actual conditioning
    adds a read-only, signed SDF grid in metres. No scene ID or strategy enters
    the neural encoder. World pose is deliberately kept outside model inputs.
    """
    sdf: np.ndarray = field(repr=False, compare=False)
    embedding_delta: tuple[float, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        delta = np.asarray(self.embedding_delta, dtype=np.float32)
        if delta.ndim != 1 or not np.isfinite(delta).all():
            raise ValueError("Expected finite scene embedding offset")
        object.__setattr__(self, "embedding_delta", tuple(map(float, delta)))
        array = np.asarray(self.sdf, dtype=np.float32)
        if array.ndim != 2 or not array.size or not np.isfinite(array).all():
            raise ValueError("Expected finite local SDF grid")
        object.__setattr__(self, "sdf", np.frombuffer(array.tobytes(), dtype=np.float32).reshape(array.shape))
        if (self.state != (0., 0.) or self.obstacles or len(self.features) != 6
                or self.features[0] <= 0 or self.features[1] != 0):
            raise ValueError("Local initial state must have zero pose, positive forward speed and no obstacle-list input")


def make_local_context(scene_id: str, goal: np.ndarray, speed: float, sdf: np.ndarray,
                       grid: Grid, horizon: int, dt: float) -> LocalSDFContext:
    """Build the same condition for a generated scene or a future live adapter."""
    return LocalSDFContext(episode=scene_id, k=0, state=(0., 0.), goal=tuple(goal),
                           obstacles=(), dt=dt, horizon=horizon,
                           compatibility=f"local-sdf-bicycle-xy-H{horizon}-dt{dt:.8g}",
                           features=(speed, 0., grid.x_min, grid.x_max, grid.y_min, grid.y_max), sdf=sdf)


@dataclass(frozen=True)
class SDFArchitecture(FlowArchitecture):
    grid: Grid | dict = field(default_factory=Grid)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.track is not None or self.knots >= self.horizon:
            raise ValueError("SDF model requires no fixed track and 1 to H-1 interior knots")
        if isinstance(self.grid, dict):
            object.__setattr__(self, "grid", Grid(**self.grid))
        if not isinstance(self.grid, Grid):
            raise ValueError("Invalid SDF architecture grid")


class LocalSDFRepresentation(SplineRepresentation):
    """Reduced residual basis without artificial zero endpoint velocities.

    Keep the original codec at full resolution for existing checkpoints.
    Reduced paths still have fixed endpoint positions and H+1 physical nodes.
    """

    def __init__(self, horizon: int, knots: int) -> None:
        super().__init__(horizon, knots, None)
        if knots < horizon - 1:
            phase = np.linspace(0., 1., horizon + 1)
            nodes = np.linspace(0., 1., knots + 2)
            # The legacy clamped basis forces zero endpoint derivatives. With
            # fewer knots this can violate the positive initial vehicle speed.
            self.basis = CubicSpline(nodes, np.eye(knots + 2), axis=0)(phase)[:, 1:-1]
            self.basis[[0, -1]] = 0.
            self.projector = np.linalg.pinv(self.basis[1:-1])
            self.basis.setflags(write=False)
            self.projector.setflags(write=False)


class SDFTrajectoryFlowModel(TrajectoryFlowModel):
    """Same flow/sampler ABI, full-resolution SDF encoder instead of obstacle pooling.

    Full-resolution normalization/decoding is unchanged. Reduced models learn
    a least-squares projection of the target nodes in the local spline basis.
    """

    def __init__(self, architecture: SDFArchitecture, guidance: Mapping[str, Mapping[str, object]],
                 *, revision: str = "untrained-local-sdf-flow-v1") -> None:
        if dict(guidance) != NOMINAL_GUIDANCE:
            raise ValueError("Local nominal training must not use side/safety guidance labels")
        super().__init__(architecture, guidance, revision=revision)
        if architecture.knots < architecture.horizon - 1:
            self.codec = LocalSDFRepresentation(architecture.horizon, architecture.knots)
        del self.obstacle_net
        grid, width = architecture.grid, architecture.context_width
        self.sdf_net = nn.Sequential(nn.Linear(grid.rows * grid.cols, width), nn.SiLU(), nn.Linear(width, width))

    def encode(self, obs: Context) -> LocalSDFContext:
        if not isinstance(obs, LocalSDFContext):
            raise ValueError("SDF model requires a vehicle-centred SDF context")
        super().encode(obs)
        grid = self.architecture.grid
        if (obs.sdf.shape != (grid.rows, grid.cols)
                or np.max(np.abs(obs.sdf)) > grid.clip + 1e-6
                or not np.allclose(obs.features[2:], [grid.x_min, grid.x_max, grid.y_min, grid.y_max], rtol=0, atol=1e-9)):
            raise ValueError("Context grid differs from frozen SDF model geometry")
        if obs.embedding_delta and len(obs.embedding_delta) != self.architecture.context_width:
            raise ValueError("Scene embedding offset width differs from frozen model")
        return obs

    def scene_embedding(self, contexts: Sequence[Context]) -> torch.Tensor:
        """Full learned scene conditioning, shared by drift and context retrieval."""
        if not len(contexts):
            raise ValueError("Expected a nonempty context batch")
        encoded = [self.encode(c) for c in contexts]
        ego = self.target_mean.new_tensor(np.stack([ego_features(c) for c in encoded]))
        ego = (ego - self.ego_mean) / self.ego_scale
        sdf = self.target_mean.new_tensor(np.stack([c.sdf for c in encoded])).flatten(1)
        pooled = self.sdf_net(sdf / self.architecture.grid.clip)
        scene = self.scene_net(torch.cat((ego, pooled), dim=-1))
        if any(c.embedding_delta for c in encoded):
            offsets = [c.embedding_delta or (0.,)*self.architecture.context_width for c in encoded]
            scene = scene + scene.new_tensor(offsets)
        return scene

    def nominal_guidance_embedding(self, count: int) -> torch.Tensor:
        # The fixed catalogue descriptor is constant, not a behaviour or safety label.
        guide = self.target_mean.new_tensor([0., 1., 0., 0., 0.]).expand(count, -1)
        return self.guidance_net(guide)

    def _embedded_condition(self, contexts: Sequence[Context], names: Sequence[str]):
        if len(contexts) != len(names) or not len(contexts) or any(name != "nominal" for name in names):
            raise ValueError("Expected a nonempty nominal context batch")
        return self.scene_embedding(contexts), self.nominal_guidance_embedding(len(contexts))
