"""Distance functions.

All functions follow the "smaller is closer" convention from :mod:`vectorforge.types`.

Squared L2 uses the expansion ``||q - x||^2 = ||q||^2 - 2<q, x> + ||x||^2`` so the expensive
part becomes one matrix multiply (handled by BLAS). Rounding can make the result slightly
negative for near-identical vectors, so it is clipped at 0.
"""

from __future__ import annotations

import numpy as np

from .types import Metric


def squared_norms(x: np.ndarray) -> np.ndarray:
    """Row-wise squared L2 norms."""
    return np.einsum("ij,ij->i", x, x)


def euclidean(queries: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances ``||q - x||``, shape (n_queries, n_base), float64.

    Computed directly from differences (no norm expansion), one query at a time. Indexes rank by
    squared L2 instead, which orders results identically without the square root.
    """
    b = np.asarray(base, dtype=np.float64)
    out = np.empty((len(queries), len(b)))
    for i, q in enumerate(np.asarray(queries, dtype=np.float64)):
        diff = b - q
        out[i] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    return out


def normalize(x: np.ndarray) -> np.ndarray:
    """Return a row-normalised copy of ``x``. Zero vectors are rejected (cosine is undefined)."""
    norms = np.sqrt(squared_norms(x.astype(np.float64, copy=False)))
    if np.any(norms == 0):
        raise ValueError("cannot normalise a zero vector (cosine similarity is undefined)")
    return (x / norms[:, None]).astype(x.dtype, copy=False)


def squared_l2(
    queries: np.ndarray, base: np.ndarray, base_sq_norms: np.ndarray | None = None
) -> np.ndarray:
    """Pairwise squared L2 distances, shape (n_queries, n_base)."""
    if base_sq_norms is None:
        base_sq_norms = squared_norms(base)
    # In-place updates: only one (n_queries, n_base) matrix is ever allocated.
    dist = queries @ base.T
    dist *= -2.0
    dist += squared_norms(queries)[:, None]
    dist += base_sq_norms[None, :]
    np.maximum(dist, 0, out=dist)
    return dist


def negative_inner_product(queries: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Pairwise ``-<q, x>``, shape (n_queries, n_base)."""
    dist = queries @ base.T
    np.negative(dist, out=dist)
    return dist


def cosine_distance_normalized(queries: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Pairwise ``1 - <q, x>`` for vectors that are already L2-normalised."""
    dist = queries @ base.T
    np.subtract(1.0, dist, out=dist)
    return dist


def pairwise(
    queries: np.ndarray,
    base: np.ndarray,
    metric: Metric,
    base_sq_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Pairwise distances under ``metric``.

    For ``COSINE`` both inputs must already be normalised (indexes do this on insert/query).
    """
    if metric is Metric.L2:
        return squared_l2(queries, base, base_sq_norms)
    if metric is Metric.IP:
        return negative_inner_product(queries, base)
    if metric is Metric.COSINE:
        return cosine_distance_normalized(queries, base)
    raise ValueError(f"unsupported metric {metric!r}")


def exact_distances(queries: np.ndarray, vectors: np.ndarray, metric: Metric) -> np.ndarray:
    """Float64 distances computed *directly* (no norm expansion), for re-ranking and auditing.

    queries: (m, d); vectors: (m, c, d) -- c candidate vectors per query. Returns (m, c).
    Cosine normalises both sides here, so callers may pass raw or normalised vectors.
    """
    q = queries.astype(np.float64)[:, None, :]
    v = vectors.astype(np.float64)
    if metric is Metric.L2:
        diff = v - q
        return np.einsum("mcd,mcd->mc", diff, diff)
    if metric is Metric.IP:
        return -np.einsum("mcd,mcd->mc", v, np.broadcast_to(q, v.shape))
    if metric is Metric.COSINE:
        # For unit vectors, 1 - cos(q, v) = ||q - v||^2 / 2. Direct differences
        # avoid cancellation close to zero and match the exhaustive reference.
        q /= np.sqrt(np.einsum("mcd,mcd->mc", q, q))[..., None]
        v /= np.sqrt(np.einsum("mcd,mcd->mc", v, v))[..., None]
        v -= q
        return 0.5 * np.einsum("mcd,mcd->mc", v, v)
    raise ValueError(f"unsupported metric {metric!r}")
