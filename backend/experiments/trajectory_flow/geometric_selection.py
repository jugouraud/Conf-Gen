"""Greedy maximin coverage over one compatible development geometry group."""

import numpy as np
from scipy.spatial.distance import cdist


class MaximinSelection:
    """Rejected candidates are not coverage centres; update only on retention."""

    def __init__(self, features: np.ndarray):
        self.features = np.asarray(features, dtype=np.float64)
        if (self.features.ndim != 2 or not len(self.features)
                or not np.isfinite(self.features).all()):
            raise ValueError("Expected finite candidate geometry features")
        self.central = np.sum((self.features - self.features.mean(axis=0))**2, axis=1)
        self.available = np.ones(len(self.features), dtype=bool)
        self.nearest = np.full(len(self.features), np.inf)
        self.retained = []

    def next_index(self) -> int | None:
        if not self.available.any():
            return None
        if self.retained:
            scores = np.where(self.available, self.nearest, -np.inf)
            index = int(np.argmax(scores))
        else:
            # Deterministic central first point, not an arbitrary extreme.
            index = int(np.argmin(np.where(self.available, self.central, np.inf)))
        self.available[index] = False
        return index

    def retain(self, index: int) -> None:
        if not 0 <= index < len(self.features) or self.available[index] or index in self.retained:
            raise ValueError("Retain only a previously selected candidate")
        self.retained.append(index)
        distances = cdist(self.features, self.features[index:index + 1], metric="sqeuclidean")[:, 0]
        np.minimum(self.nearest, distances, out=self.nearest)
