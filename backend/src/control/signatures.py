"""Trajectory adapter for the shared CoDRe fixed-probe mathematics."""

import numpy as np

from backend.src.codre.evaluate_signatures import evaluate_probe_response
from backend.src.codre.measure_signature_distances import (
    signature_distances as signature_distances,
)
from backend.src.codre.repair_signatures import mix_signatures as mix_signatures
from backend.src.codre.score_anchor_distances import aggregate_anchor_distances, joint_flags
from backend.src.control.contracts import Context, Decision, Detector, ProbeBank
from backend.src.control.model import TrajectoryModel


def evaluate_signature(
    model: TrajectoryModel, probes: ProbeBank, c: Context, a: str
) -> np.ndarray:
    model.assert_frozen()
    if model.revision != probes.model_revision:
        raise ValueError("Probe/model revision mismatch")
    result = evaluate_probe_response(
        probes.states, probes.times,
        lambda x, t: model.drift(x, t, c, a), model.baseline,
    )
    model.assert_frozen()
    return result


def score_signature(signature: np.ndarray, detector: Detector) -> Decision:
    method = {
        "nearest": "euclidean",
        "mean": "anchor_static",
        "exponential": "anchor_adaptive",
    }
    spec = {"method": method[detector.aggregation], "bandwidth": detector.bandwidth}
    scores = [
        float(
            aggregate_anchor_distances(
                signature_distances(signature, np.stack([a.signature for a in bank])),
                spec,
            )
        )
        for bank in (detector.safe, detector.unsafe)
    ]
    flags = joint_flags(scores[0], scores[1], detector.r_safe, detector.r_unsafe)
    return Decision(scores[0], scores[1], *flags)
