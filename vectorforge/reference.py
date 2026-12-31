"""Exhaustive float64 search: the correctness reference for everything else in VectorForge.

Every query is compared with every base vector by direct float64 arithmetic. There is no norm
expansion, no cached float32 value and no candidate selection, so no neighbour can be excluded
before its accurate distance is known. Results are ordered by (distance, row).

"Exact" here means exact up to float64 rounding, for the float32 vectors it is given. It is much
slower than certified ``FlatIndex``; use it for ground truth validation.
"""

from __future__ import annotations

import numpy as np

from .distance import exact_distances, normalize
from .types import Metric, check_k


def exhaustive_search(
    base: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: Metric | str = Metric.L2,
    *,
    max_block_bytes: int = 32 * 1024 * 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (rows, float64 distances), each (n_queries, min(k, n_base)).

    The base is scanned in blocks of rows whose float64 working copies take about
    ``max_block_bytes``. Each query keeps its best k (distance, row) pairs across blocks.
    """
    k = check_k(k)
    metric = Metric.parse(metric)
    if base.ndim != 2 or queries.ndim != 2 or base.shape[1] != queries.shape[1]:
        raise ValueError(f"incompatible shapes: base {base.shape}, queries {queries.shape}")
    n, dim = base.shape
    if n == 0:
        raise ValueError("base must not be empty")
    nq = queries.shape[0]
    q64 = queries.astype(np.float64)
    if metric is Metric.COSINE:
        q64 /= _norms(q64)

    best_d = [np.empty(0) for _ in range(nq)]
    best_rows = [np.empty(0, dtype=np.int64) for _ in range(nq)]
    block = max(1, max_block_bytes // (2 * 8 * dim))  # block copy + difference buffer
    for start in range(0, n, block):
        x = base[start : start + block].astype(np.float64)
        if metric is Metric.COSINE:
            x /= _norms(x)
        rows = np.arange(start, start + x.shape[0])
        diff = np.empty_like(x) if metric is not Metric.IP else None
        for i in range(nq):
            if diff is not None:
                np.subtract(x, q64[i], out=diff)
                d = np.einsum("ij,ij->i", diff, diff)
                if metric is Metric.COSINE:
                    d *= 0.5
            else:
                d = -np.einsum("ij,j->i", x, q64[i])
            best_d[i], best_rows[i] = _merge(best_d[i], best_rows[i], d, rows, k)
    return np.stack(best_rows), np.stack(best_d)


def row_distances(
    base: np.ndarray, queries: np.ndarray, rows: np.ndarray, metric: Metric, chunk: int = 64,
    *, normalize_cosine_inputs: bool = False,
) -> np.ndarray:
    """Float64 distances from each query to its own list of base rows. Row -1 gives inf.

    Works on ``chunk`` queries at a time so scoring results does not need much memory.
    For benchmark cosine comparisons, normalize raw inputs to float32 as the indexes do.
    """
    if normalize_cosine_inputs and metric is Metric.COSINE:
        queries = normalize(queries.astype(np.float32, copy=False))
    out = np.empty(rows.shape, dtype=np.float64)
    for s in range(0, rows.shape[0], chunk):
        r = rows[s : s + chunk]
        candidates = base[np.maximum(r, 0)]
        if normalize_cosine_inputs and metric is Metric.COSINE:
            flat = candidates.reshape(-1, base.shape[1]).astype(np.float32, copy=False)
            candidates = normalize(flat).reshape(candidates.shape)
        out[s : s + chunk] = exact_distances(queries[s : s + chunk], candidates, metric)
    out[rows < 0] = np.inf
    return out


def _norms(x: np.ndarray) -> np.ndarray:
    norms = np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]
    if np.any(norms == 0):
        raise ValueError("cosine distance is undefined for a zero vector")
    return norms


def _merge(
    d_old: np.ndarray, r_old: np.ndarray, d_new: np.ndarray, r_new: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Best k pairs of both inputs, ordered by (distance, row)."""
    d, r = np.concatenate([d_old, d_new]), np.concatenate([r_old, r_new])
    if d.size > k:
        keep = d <= np.partition(d, k - 1)[k - 1]  # keeps every tie at rank k
        d, r = d[keep], r[keep]
    order = np.lexsort((r, d))[:k]
    return d[order], r[order]
