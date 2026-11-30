"""Resident FP64 distance geometry for one frozen detector configuration."""
from dataclasses import dataclass

import numpy as np

from backend.src.detection.calibration import aggregate_anchor_distances
from backend.src.trajectory_flow.adaptive_anchors import AnchorBank, ClassScores


@dataclass(frozen=True)
class _Geometry:
    origin: np.ndarray
    centered: np.ndarray
    norms: np.ndarray

    @classmethod
    def build(cls, refs):
        origin = refs[0].copy()
        centered = np.ascontiguousarray(refs - origin, dtype=np.float64)
        norms = np.einsum('ij,ij->i', centered, centered)
        for value in (origin, centered, norms):
            value.setflags(write=False)
        return cls(origin, centered, norms)

    def selected_distances(self, values, indices):
        # Adaptive retrieval only needs K original-space distances. Preserve
        # the same centered Gram formula; bound the (batch,K,D) allocation.
        result = np.empty(indices.shape, dtype=np.float64)
        for i, (value, ids) in enumerate(zip(values, indices, strict=True)):
            q = value - self.origin
            squared = np.dot(q, q) + self.norms[ids] - 2 * (self.centered[ids] @ q)
            if not np.isfinite(squared).all():
                raise ValueError("Nonfinite selected distance")
            result[i] = np.sqrt(np.maximum(squared, 0))
        return result

    def distances(self, values):
        q = values - self.origin
        squared = np.einsum('ij,ij->i', q, q)[:, None] + self.norms - 2 * (q @ self.centered.T)
        if not np.isfinite(squared).all():
            raise ValueError('Nonfinite online distance')
        return np.sqrt(np.maximum(squared, 0, out=squared), out=squared)


class ResidentAnchorScorer:
    """Keep only the geometry required by the deployed configuration in RAM.

    Same original-space RMS and stable tie rule as score_anchor_banks. No ANN,
    reduced precision, frozen-neighborhood approximation or threshold changes.
    Inputs are an immutable, verified AnchorBank owned by the resident engine.
    """

    def __init__(self, bank: AnchorBank, configuration: str):
        if configuration not in {'fixed', 'pair_mean', 'leace'}:
            raise ValueError('Unknown online detector')
        self.bank, self.configuration = bank, configuration
        self.safe = _Geometry.build(bank.safe)
        self.unsafe = _Geometry.build(bank.unsafe)
        self.mid = _Geometry.build(bank.midpoints) if configuration == 'pair_mean' else None
        self.ps = _Geometry.build(bank.projected_safe) if configuration == 'leace' else None
        self.pu = _Geometry.build(bank.projected_unsafe) if configuration == 'leace' else None

    def score(self, signatures: np.ndarray) -> ClassScores:
        values = np.asarray(signatures, dtype=np.float64)
        if (values.ndim != 3 or values.shape[1:] != self.bank.shape
                or not 1 <= len(values) <= 32 or not np.isfinite(values).all()):
            raise ValueError('Invalid online signature batch')
        q = values.reshape(len(values), -1)
        si = ui = None
        if self.configuration == 'pair_mean':
            mid = self.mid.distances(q)
            si = np.argsort(mid, axis=1, kind='stable')[:, :self.bank.k]
            ui = np.argsort(mid[:, :self.bank.paired_count], axis=1, kind='stable')[:, :self.bank.k]
        elif self.configuration == 'leace':
            projected = self.bank.eraser.transform(q)
            si = np.argsort(self.ps.distances(projected), axis=1, kind='stable')[:, :self.bank.k]
            ui = np.argsort(self.pu.distances(projected), axis=1, kind='stable')[:, :self.bank.k]
        if si is None:
            ds, du = self.safe.distances(q), self.unsafe.distances(q)
        else:
            ds = self.safe.selected_distances(q, si)
            du = self.unsafe.selected_distances(q, ui)
        scale = np.sqrt(self.bank.shape[0])
        spec = {'method': self.bank.method}
        return ClassScores(aggregate_anchor_distances(ds / scale, spec),
                           aggregate_anchor_distances(du / scale, spec), si, ui)
