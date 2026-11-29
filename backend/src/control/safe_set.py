"""One-class safe-set scoring for fixed trajectory-model signatures."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from backend.src.control.contracts import Context, ProbeBank
from backend.src.control.model import TrajectoryModel
from backend.src.control.signatures import evaluate_signature, signature_distances
from backend.src.mpc.geometry import frozen_array


def nearest_safe_reference_distance(
    signature: np.ndarray, references: np.ndarray
) -> float:
    """Return the nearest-anchor RMS field distance for one signature."""
    signature = np.asarray(signature, dtype=np.float64)
    references = np.asarray(references, dtype=np.float64)
    if (
        signature.ndim < 2
        or references.ndim != signature.ndim + 1
        or references.shape[1:] != signature.shape
        or not len(references)
        or not np.isfinite(signature).all()
        or not np.isfinite(references).all()
    ):
        raise ValueError("Invalid safe signature or reference bank")
    return float(signature_distances(signature, references).min())


@dataclass(frozen=True)
class SafeSetDecision:
    distance: float
    accepted: bool


@dataclass(frozen=True)
class SafeSetRule:
    """Closed safe set around frozen safe references under one fixed probe bank."""

    probes: ProbeBank
    references: np.ndarray
    threshold: float

    def __post_init__(self) -> None:
        references = frozen_array(self.references)
        if isinstance(self.threshold, bool) or not isinstance(self.threshold, Real):
            raise ValueError("Safe-set threshold must be a real number")
        threshold = float(self.threshold)
        if (
            references.ndim != self.probes.states.ndim + 1
            or references.shape[1:] != self.probes.states.shape
            or not len(references)
            or not np.isfinite(threshold)
            or threshold < 0
        ):
            raise ValueError("Invalid safe-set references or threshold")
        object.__setattr__(self, "references", references)
        object.__setattr__(self, "threshold", threshold)

    def score_signature(self, signature: np.ndarray) -> float:
        return nearest_safe_reference_distance(signature, self.references)

    def evaluate(
        self, model: TrajectoryModel, context: Context, guidance: str
    ) -> SafeSetDecision:
        if model.revision != self.probes.model_revision:
            raise ValueError("Safe-set rule and model revisions differ")
        signature = evaluate_signature(model, self.probes, context, guidance)
        distance = self.score_signature(signature)
        return SafeSetDecision(distance, distance <= self.threshold)
