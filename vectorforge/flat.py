"""Flat (brute-force) index: exact k-nearest-neighbour search over every stored vector.

Each query chunk is processed in two passes:

1. **Screening (float32, BLAS).** Every distance is computed with one matrix multiply
   (``||q||^2 - 2<q,x> + ||x||^2`` for L2). Float32 rounding makes these values approximate, but
   the error has a proven worst-case bound ``E`` (see :func:`screening_error_bound`). Let ``t``
   be the k-th smallest screened distance. The true k-th distance is at most ``t + E``, and any
   vector screened above ``t + 2E`` is truly above ``t + E``, so it is provably farther than
   the true k-th neighbour and can be discarded. All others, including every vector tied with
   the true k-th neighbour, are kept. Usually all of them fall inside a small fixed pool of the
   best screened vectors, which one ``argpartition`` checks (see :func:`certified_survivors`).
2. **Exact re-rank (float64).** The surviving candidates' distances are recomputed directly in
   float64 (no norm expansion) and sorted by (distance, row).

The result equals an exhaustive float64 search of the stored float32 vectors (ties broken by
lowest row), which is what :mod:`vectorforge.reference` computes. It is "exact" up to float64
rounding of those direct distances, not beyond.

If a query has more than ``max_candidates`` survivors (vectors so large, or so close together,
that the float32 bound cannot separate them), that query falls back to the direct float64 search
in :mod:`vectorforge.reference`: still exact, but much slower. Centring such data (subtracting
the mean vector, which leaves L2 distances unchanged) avoids the fallback.

The bound assumes IEEE-754 float32 arithmetic inside BLAS, which holds for OpenBLAS and MKL.
Ground-truth generation cross-checks a sample of queries against the direct reference, so a
violation would be detected.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import Index
from .distance import exact_distances, pairwise
from .reference import exhaustive_search
from .types import Metric, SearchResult

_U32 = float(np.finfo(np.float32).eps) / 2  # unit roundoff of float32 (2^-24)
_TINY32 = float(np.finfo(np.float32).tiny)


class FlatIndex(Index):
    kind = "flat"

    def __init__(
        self,
        dim: int,
        metric: Metric | str = Metric.L2,
        *,
        max_chunk_bytes: int = 256 * 1024 * 1024,
        max_candidates: int | None = None,
    ) -> None:
        """
        Args:
            max_chunk_bytes: budget for the temporary arrays of one query chunk. It does not
                cover the stored vectors, the results or the rest of the process, and a chunk
                always holds at least one query even if that exceeds the budget.
            max_candidates: when a query's survivors do not fit the fixed candidate pool, the most
                it may have before it switches to the direct float64 fallback. Default
                ``max(1024, 32 * k)``.
        """
        super().__init__(dim, metric)
        if max_chunk_bytes < 1:
            raise ValueError("max_chunk_bytes must be positive")
        if max_candidates is not None and max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        self.max_chunk_bytes = int(max_chunk_bytes)
        self.max_candidates = max_candidates

    def memory_bytes(self) -> int:
        return self.store.nbytes()

    def _search(self, queries: np.ndarray, k: int, **params: Any) -> SearchResult:
        if params:
            raise TypeError(f"FlatIndex.search takes no extra parameters, got {sorted(params)}")
        n, nq = self.ntotal, queries.shape[0]
        kk = min(k, n)
        ids, dists = self._padded(nq, k)
        base, row_ids = self.store.vectors, self.store.ids
        cap = max(kk, self.max_candidates or max(1024, 32 * kk))
        pool = min(n, kk + max(16, kk // 4))  # fixed candidate pool tried first
        bound = screening_error_bound(queries, self.store.sq_norms, self.metric)

        # Per query row: float32 distances + int64 argpartition output, plus re-rank pairs.
        row_bytes = n * (4 + 8) + pool * 16
        chunk = max(1, self.max_chunk_bytes // row_bytes)
        pair_block = max(1, self.max_chunk_bytes // (self.dim * 8 * 3))
        n_rerank = 0
        fallback: list[int] = []

        for start in range(0, nq, chunk):
            stop = min(start + chunk, nq)
            q = queries[start:stop]
            d32 = pairwise(q, base, self.metric, self.store.sq_norms)
            r, c, over = certified_survivors(d32, kk, pool, cap, bound[start:stop])
            del d32
            fallback.extend((over + start).tolist())
            d64 = np.empty(r.size, dtype=np.float64)
            for s in range(0, r.size, pair_block):
                e = min(s + pair_block, r.size)
                d64[s:e] = exact_distances(q[r[s:e]], base[c[s:e], None, :], self.metric)[:, 0]
            n_rerank += r.size
            order = np.lexsort((c, d64, r))  # by query, then distance, then lowest row
            r, c, d64 = r[order], c[order], d64[order]
            rank = np.arange(r.size) - np.searchsorted(r, r)  # position within each query
            keep = rank < kk
            ids[r[keep] + start, rank[keep]] = row_ids[c[keep]]
            dists[r[keep] + start, rank[keep]] = d64[keep]

        if fallback:
            rows = np.asarray(fallback)
            ref_rows, ref_d = exhaustive_search(base, queries[rows], kk, self.metric)
            ids[rows, :kk] = row_ids[ref_rows]
            dists[rows, :kk] = ref_d
        counters = {"screen": nq * n, "rerank": n_rerank, "fallback": len(fallback) * n}
        return SearchResult(ids, dists, ndis=sum(counters.values()), counters=counters)


def certified_survivors(
    d32: np.ndarray, k: int, pool: int, cap: int, bound: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate (query, column) pairs that may be in the exact top-k, plus overflowing queries.

    A query's survivors are all columns with ``d32 <= t + 2*bound``, where ``t`` is its k-th
    smallest screened distance. Fast path: one ``argpartition`` finds the ``pool`` smallest
    values (and so the k-th); if the pool-th already exceeds the threshold, every survivor
    lies inside the pool (the re-rank then also sees a few extra, harmless columns). Only the
    rare queries that fail this check scan their whole row; those with more than ``cap``
    survivors are returned in ``over`` for the direct fallback.
    """
    m, n = d32.shape
    if pool >= n:  # the whole row is the pool
        r = np.repeat(np.arange(m), n)
        return r, np.tile(np.arange(n), m), np.empty(0, dtype=np.int64)
    # Single split point: two split points cost ~2.4x more (measured). Position pool-1 holds the
    # pool-th smallest value, and the k-th smallest overall is the k-th smallest inside the pool.
    part = np.argpartition(d32, pool - 1, axis=1)[:, :pool]
    pool_d = np.take_along_axis(d32, part, axis=1)
    kth = np.partition(pool_d, k - 1, axis=1)[:, k - 1]
    threshold = kth.astype(np.float64) + 2.0 * bound
    certified = pool_d[:, pool - 1] > threshold
    ok = np.flatnonzero(certified)
    r_parts = [np.repeat(ok, pool)]
    c_parts = [part[ok].ravel()]
    del part, pool_d
    over: list[int] = []
    for i in np.flatnonzero(~certified):  # rare: survivors may lie outside the pool
        cols = np.flatnonzero(d32[i] <= threshold[i])
        if cols.size > cap:
            over.append(int(i))
            continue
        r_parts.append(np.full(cols.size, i))
        c_parts.append(cols)
    return np.concatenate(r_parts), np.concatenate(c_parts), np.asarray(over, dtype=np.int64)


def screening_error_bound(
    queries: np.ndarray, base_sq_norms: np.ndarray, metric: Metric
) -> np.ndarray:
    """Upper bound on |float32 screened distance - exact distance|, per query (float64).

    For a length-d float32 dot product, any summation order gives an error of at most
    ``gamma_d * ||q|| * ||x||`` with ``gamma_d = d*u / (1 - d*u)`` (Higham, *Accuracy and
    Stability of Numerical Algorithms*, §3.1). The L2 expansion adds two squared norms with the
    same kind of error and three more rounded operations, so with ``R = ||q|| + max ||x||``:

        L2:     |error| <= (gamma_d + 3u) * R^2  (plus a term for float32 underflow)
        IP:     |error| <= gamma_d * ||q|| * max ||x||
        cosine: as IP, plus 1 - <q,x> rounding and the normalisation error of stored vectors.

    The result is doubled as a safety margin. ``max ||x||`` is taken from the cached float32
    squared norms, inflated by their own worst-case error.
    """
    d = queries.shape[1]
    gamma = d * _U32 / (1 - d * _U32)
    q_norm = np.sqrt(np.einsum("ij,ij->i", queries.astype(np.float64), queries.astype(np.float64)))
    max_x = float(np.sqrt(float(base_sq_norms.max()) * (1 + 2 * gamma) + _TINY32))
    underflow = 4 * d * _TINY32
    if metric is Metric.L2:
        bound = (gamma + 3 * _U32) * (q_norm + max_x) ** 2 + underflow
    elif metric is Metric.IP:
        bound = gamma * q_norm * max_x + underflow
    else:  # cosine on stored, normalised vectors
        bound = (gamma + 2 * _U32) * q_norm * max_x + 4 * _U32 + underflow
    return 2.0 * bound * (1 + 4 * _U32)
