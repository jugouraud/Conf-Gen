"""FP64 distances over fixed-probe response signatures of any latent shape."""

import numpy as np
import torch


def calculate_pairwise_euclidean_distances(
    queries, references, *, reference_squared_norms=None
):
    """Float64 avoids cancellation/TF32 errors for long field signatures."""
    if (
        queries.ndim != 2
        or references.ndim != 2
        or queries.shape[1] != references.shape[1]
        or len(references) == 0
    ):
        raise ValueError(
            "Expected two matching feature matrices and nonempty references"
        )
    q, r = queries.double(), references.double()
    norms = (
        torch.linalg.vector_norm(r, dim=1).square()
        if reference_squared_norms is None
        else reference_squared_norms
    )
    squared = (
        torch.linalg.vector_norm(q, dim=1).square()[:, None]
        + norms[None, :]
        - 2 * (q @ r.T)
    )
    distances = squared.clamp_min_(0).sqrt_()
    if not torch.isfinite(distances).all():
        raise ValueError("Non-finite Euclidean distance matrix")
    return distances


PROBE_AGGREGATIONS = ("rms", "max")


def validate_probe_aggregation(value):
    if value not in PROBE_AGGREGATIONS:
        raise ValueError(f"Unknown probe aggregation {value!r}; choose rms or max")
    return value


def calculate_probe_deviation_matrix(
    queries, references, *, probe_aggregation="rms", weights=None
):
    """Reduce L2 deviations across probes, before any aggregation over anchors.

    Inputs have shape (conditions, probes, latent coordinates). Max uses unweighted
    probe L2 norms. RMS uses the normalized quadrature weights (uniform by default).
    """
    validate_probe_aggregation(probe_aggregation)
    if (
        queries.ndim != 3
        or references.ndim != 3
        or queries.shape[1:] != references.shape[1:]
        or not len(queries)
        or not len(references)
        or not queries.shape[1]
        or not queries.shape[2]
    ):
        raise ValueError("Expected nonempty matching prompt/probe/coordinate tensors")
    if not torch.isfinite(queries).all() or not torch.isfinite(references).all():
        raise ValueError("Nonfinite probe values")
    count = queries.shape[1]
    weights = (
        torch.full((count,), 1 / count, dtype=torch.float64, device=queries.device)
        if weights is None
        else torch.as_tensor(weights, dtype=torch.float64, device=queries.device)
    )
    if (
        weights.shape != (count,)
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
        or not torch.isclose(
            weights.sum(), torch.tensor(1.0, dtype=weights.dtype, device=weights.device)
        )
    ):
        raise ValueError("Probe weights must be finite, nonnegative and sum to one")
    result = torch.zeros(
        (len(queries), len(references)), dtype=torch.float64, device=queries.device
    )
    for probe in range(count):
        distances = calculate_pairwise_euclidean_distances(
            queries[:, probe], references[:, probe]
        )
        if probe_aggregation == "max":
            torch.maximum(result, distances, out=result)
        else:
            result.add_(weights[probe] * distances.square())
    return result if probe_aggregation == "max" else result.sqrt_()


def signature_distances(query: np.ndarray, references: np.ndarray) -> np.ndarray:
    """rho = Frobenius norm / sqrt(J), using the repository RMS kernel."""
    query = np.asarray(query, dtype=np.float64)
    references = np.asarray(references, dtype=np.float64)
    if (
        query.ndim < 2
        or references.ndim != query.ndim + 1
        or references.shape[1:] != query.shape
    ):
        raise ValueError("Mismatched signature dimensions")
    # Translate both operands by the query before the shared Gram kernel. This
    # preserves rho and avoids cancellation at identical/nearly identical fields.
    q = torch.zeros((1, len(query), query[0].size), dtype=torch.float64)
    r = torch.tensor((references - query).reshape(len(references), len(query), -1))
    return calculate_probe_deviation_matrix(q, r)[0].numpy()
