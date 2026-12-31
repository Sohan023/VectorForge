"""IVF-Flat: an inverted file index over K-Means cells.

Build
-----
1. ``train(x)``: K-Means++ / Lloyd (:mod:`vectorforge.kmeans`) on a seeded sample of ``x``
   gives ``nlist`` centroids.
2. ``add(x)``: vectors go into the shared :class:`VectorStore` (the only copy of the data) and
   each is assigned to its nearest centroid. The store's rows are then reordered so that every
   inverted list is one contiguous block of rows: list ``l`` is rows
   ``list_offsets[l]:list_offsets[l + 1]``. No separate list arrays are needed, and a probed
   list is read sequentially from memory (measured: 2x faster screening than reading scattered
   rows). Inside a list, rows stay in insertion order. External ids never change.

Search
------
1. Score the query against all centroids and take the ``nprobe`` best lists.
2. The rows of those lists are the candidates. Each stored vector is in exactly one list, so
   candidates are never duplicated.
3. Choose the top-k among the candidates with the same certified procedure as
   :class:`FlatIndex`: float32 screening, the proven error bound, a float64 re-rank of the
   survivors with the same ``exact_distances`` code, and the direct float64 fallback. Ties go
   to the vector inserted first, which is Flat's "lowest row" rule.

So IVF's only approximation is *which* vectors are examined. Among the examined ones the result
is exact, and with ``nprobe == nlist`` it equals :class:`FlatIndex` (tests check this).
If the probed lists hold fewer than k vectors, the missing slots are padded with id ``-1`` and
distance ``inf``, as for an index smaller than k.

Two backends do the screening:

* ``"numba"`` (default): one compiled loop over queries reads the probed row ranges directly,
  with no gathered copy and no per-query Python overhead. The float64 re-rank of all survivors
  is then one batched NumPy call.
* ``"numpy"``: a per-query NumPy implementation, kept as the readable reference; tests check
  that both backends return identical ids and distances.

Metrics
-------
=========  ===========================================  ==============================
metric     clustering                                    list selection
=========  ===========================================  ==============================
l2         Euclidean K-Means                             smallest squared L2 to centroid
cosine     spherical K-Means on normalised vectors       largest cosine to centroid
ip         Euclidean K-Means on the raw vectors          largest inner product
=========  ===========================================  ==============================

For ``ip`` the cells are a heuristic (maximum inner product has no matching Voronoi cells), so
recall at a given ``nprobe`` can be lower than for l2 or cosine. Results are still exact among
the probed candidates.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .base import Index
from .distance import exact_distances, pairwise
from .flat import certified_survivors, screening_error_bound
from .kmeans import DEFAULT_CHUNK_BYTES, CentroidScorer, KMeansResult, kmeans
from .reference import exhaustive_search
from .types import Metric, SearchResult, VectorForgeError

_TRAIN_OBJECTIVE = {Metric.L2: "l2", Metric.COSINE: "spherical", Metric.IP: "l2"}
_PROBE_METRIC = {Metric.L2: "l2", Metric.COSINE: "spherical", Metric.IP: "ip"}
_MAX_ROWS = int(np.iinfo(np.int32).max)


class NotTrainedError(VectorForgeError):
    """The index needs ``train()`` before vectors can be added or searched."""


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


class IVFIndex(Index):
    kind = "ivf"
    requires_training = True

    def __init__(
        self,
        dim: int,
        metric: Metric | str = Metric.L2,
        *,
        nlist: int = 1024,
        nprobe: int | None = None,
        train_size: int | None = None,
        max_iter: int = 25,
        tol: float = 1e-4,
        seed: int = 0,
        max_candidates: int | None = None,
        max_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        backend: str = "numba",
    ) -> None:
        """
        Args:
            nlist: number of K-Means cells (inverted lists).
            nprobe: default number of lists searched per query (default ``min(8, nlist)``);
                ``search(..., nprobe=n)`` overrides it. Must be between 1 and ``nlist``.
            train_size: K-Means trains on a seeded sample of this many vectors. Default
                ``64 * nlist`` (all vectors if there are fewer).
            max_iter, tol, seed: K-Means settings (see :func:`vectorforge.kmeans.kmeans`).
            max_candidates: survivors per query above which the direct float64 fallback is
                used, as in :class:`FlatIndex`. Default ``max(1024, 32 * k)``.
            max_chunk_bytes: memory budget for K-Means, centroid scoring and re-rank chunks.
            backend: ``"numba"`` (compiled screening) or ``"numpy"`` (reference).
        """
        super().__init__(dim, metric)
        self.nlist = _positive_int("nlist", nlist)
        self.nprobe = self._check_nprobe(min(8, self.nlist) if nprobe is None else nprobe)
        self.train_size = None if train_size is None else _positive_int("train_size", train_size)
        if self.train_size is not None and self.train_size < self.nlist:
            raise ValueError(f"train_size ({self.train_size}) must be >= nlist ({self.nlist})")
        self.max_iter = _positive_int("max_iter", max_iter)
        if tol < 0:
            raise ValueError(f"tol must be >= 0, got {tol}")
        self.tol = float(tol)
        self.seed = int(seed)
        if max_candidates is not None:
            _positive_int("max_candidates", max_candidates)
        self.max_candidates = max_candidates
        self.max_chunk_bytes = _positive_int("max_chunk_bytes", max_chunk_bytes)
        if backend not in ("numba", "numpy"):
            raise ValueError(f"backend must be 'numba' or 'numpy', got {backend!r}")
        self.backend = backend

        self.centroids: np.ndarray | None = None
        self.kmeans_result: KMeansResult | None = None
        self.train_s: float | None = None
        self._scorer: CentroidScorer | None = None
        self.list_offsets = np.zeros(self.nlist + 1, dtype=np.int64)
        self._insert_pos = np.empty(0, dtype=np.int32)  # insertion order of every row (ties)
        self._max_sq_norm = np.zeros(1, dtype=np.float32)  # all the error bound needs

    # ---- training and insertion ---------------------------------------------------------

    @property
    def is_trained(self) -> bool:
        return self.centroids is not None

    def train(self, vectors: np.ndarray) -> KMeansResult:
        """Learn the ``nlist`` centroids. Vectors already stored are re-assigned."""
        x = self._prepare(vectors, "training vectors")
        if x.shape[0] < self.nlist:
            raise ValueError(f"need at least nlist={self.nlist} training vectors, got {x.shape[0]}")
        size = self.train_size if self.train_size is not None else 64 * self.nlist
        t0 = time.perf_counter()
        res = kmeans(
            x,
            self.nlist,
            objective=_TRAIN_OBJECTIVE[self.metric],
            max_iter=self.max_iter,
            tol=self.tol,
            seed=self.seed,
            sample_size=min(size, x.shape[0]),
            max_chunk_bytes=self.max_chunk_bytes,
        )
        self.train_s = time.perf_counter() - t0
        self.centroids, self.kmeans_result = res.centroids, res
        self._scorer = CentroidScorer(res.centroids, _PROBE_METRIC[self.metric])
        self._rebuild_lists(self._assign(self.store.vectors))
        return res

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        if not self.is_trained:
            raise NotTrainedError("IVFIndex must be trained before add(); call train(x) first")
        return super().add(vectors, ids)

    def _on_add(self, start_row: int, end_row: int) -> None:
        if end_row > _MAX_ROWS:
            raise VectorForgeError(f"IVFIndex holds at most {_MAX_ROWS} vectors")
        old = np.repeat(np.arange(self.nlist, dtype=np.int64), np.diff(self.list_offsets))
        new = self._assign(self.store.vectors[start_row:end_row])
        n_before = self._insert_pos.size
        self._insert_pos = np.concatenate(
            [self._insert_pos, np.arange(n_before, n_before + end_row - start_row, dtype=np.int32)]
        )
        self._rebuild_lists(np.concatenate([old, new]))

    def _assign(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return np.empty(0, dtype=np.int64)
        assert self._scorer is not None
        return self._scorer.nearest(x, 1, self.max_chunk_bytes)[:, 0]

    def _rebuild_lists(self, labels: np.ndarray) -> None:
        """Group rows by list and original insertion position, including after retraining.

        O(n log n) plus one pass over the vectors per ``add()`` call: add in large batches.
        """
        order = np.lexsort((self._insert_pos, labels))
        if not np.array_equal(order, np.arange(order.size)):
            self.store.reorder(order)
            self._insert_pos = self._insert_pos[order]
        if self.ntotal:
            self._max_sq_norm = self.store.sq_norms.max(keepdims=True)
        counts = np.bincount(labels, minlength=self.nlist)
        self.list_offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)

    # ---- search ---------------------------------------------------------------------------

    def _check_nprobe(self, nprobe: Any) -> int:
        nprobe = _positive_int("nprobe", nprobe)
        if nprobe > self.nlist:
            raise ValueError(f"nprobe ({nprobe}) must be <= nlist ({self.nlist})")
        return nprobe

    def _search(self, queries: np.ndarray, k: int, **params: Any) -> SearchResult:
        nprobe = self._check_nprobe(params.pop("nprobe", self.nprobe))
        if params:
            raise TypeError(f"IVFIndex.search takes only nprobe, got {sorted(params)}")
        if self._scorer is None:
            raise NotTrainedError("IVFIndex must be trained before search")
        nq = queries.shape[0]
        ids, dists = self._padded(nq, k)
        probes = self._scorer.nearest(queries, nprobe, self.max_chunk_bytes)
        # The bound depends on the stored vectors only through their largest norm (cached).
        bound = screening_error_bound(queries, self._max_sq_norm, self.metric)
        if self.backend == "numba":
            counters = self._search_compiled(queries, k, probes, bound, ids, dists)
        else:
            counters = self._search_numpy(queries, k, probes, bound, ids, dists)
        counters = {"centroid": nq * self.nlist, **counters}
        return SearchResult(ids, dists, ndis=sum(counters.values()), counters=counters)

    def _candidates(self, lists: np.ndarray) -> np.ndarray:
        """Rows of the given lists, in insertion order (so column order is the tie order)."""
        starts = self.list_offsets[lists]
        sizes = self.list_offsets[lists + 1] - starts
        total = int(sizes.sum())
        if total == 0:
            return np.empty(0, dtype=np.int64)
        # output slot j of list l reads row starts[l] + (j - first output slot of l)
        rows = np.arange(total) + np.repeat(starts - (np.cumsum(sizes) - sizes), sizes)
        return rows[np.argsort(self._insert_pos[rows], kind="stable")]

    def _search_numpy(
        self, queries: np.ndarray, k: int, probes: np.ndarray, bound: np.ndarray,
        ids: np.ndarray, dists: np.ndarray,
    ) -> dict[str, int]:
        base, row_ids, sq = self.store.vectors, self.store.ids, self.store.sq_norms
        counters = {"screen": 0, "rerank": 0, "fallback": 0}
        for i in range(queries.shape[0]):
            rows = self._candidates(probes[i])
            if rows.size == 0:
                continue
            kk = min(k, rows.size)
            top, d64, n_rerank, fallback = _exact_topk(
                queries[i : i + 1], base, sq, rows, kk, self.metric, bound[i : i + 1],
                self.max_candidates,
            )
            ids[i, :kk] = row_ids[top]
            dists[i, :kk] = d64
            counters["screen"] += rows.size
            counters["rerank"] += n_rerank
            counters["fallback"] += fallback
        return counters

    def _search_compiled(
        self, queries: np.ndarray, k: int, probes: np.ndarray, bound: np.ndarray,
        ids: np.ndarray, dists: np.ndarray,
    ) -> dict[str, int]:
        from . import _ivf_kernels as kern  # lazy: importing Numba costs ~0.5 s

        base, row_ids, sq = self.store.vectors, self.store.ids, self.store.sq_norms
        code = {Metric.L2: kern.L2, Metric.IP: kern.IP, Metric.COSINE: kern.COSINE}[self.metric]
        cap = max(k, self.max_candidates or max(1024, 32 * k))
        q_sq = np.einsum("ij,ij->i", queries, queries)  # as in distance.squared_l2
        counters = {"screen": 0, "rerank": 0, "fallback": 0}
        chunk = max(1, self.max_chunk_bytes // (cap * 8 * 4))
        pair_block = max(1, self.max_chunk_bytes // (self.dim * 8 * 3))
        for s in range(0, queries.shape[0], chunk):
            e = min(s + chunk, queries.shape[0])
            m = e - s
            surv = np.empty((m, cap), dtype=np.int64)
            n_surv = np.zeros(m, dtype=np.int64)
            n_cand = np.zeros(m, dtype=np.int64)
            over = np.zeros(m, dtype=np.bool_)
            kern.screen_candidates(
                queries[s:e], q_sq[s:e], base, sq, self.list_offsets, probes[s:e], k, code,
                bound[s:e], cap, surv, n_surv, n_cand, over,
            )
            counters["screen"] += int(n_cand.sum())
            r = np.repeat(np.arange(m), n_surv)
            rows = surv[np.arange(cap)[None, :] < n_surv[:, None]]  # row-major: grouped by r
            del surv
            q = queries[s:e]
            d64 = np.empty(rows.size, dtype=np.float64)
            for a in range(0, rows.size, pair_block):
                b = min(a + pair_block, rows.size)
                d64[a:b] = exact_distances(q[r[a:b]], base[rows[a:b], None, :], self.metric)[:, 0]
            counters["rerank"] += int(rows.size)
            # by query, then distance, then insertion order (Flat's lowest-row rule)
            order = np.lexsort((self._insert_pos[rows], d64, r))
            r, rows, d64 = r[order], rows[order], d64[order]
            rank = np.arange(r.size) - np.searchsorted(r, r)
            keep = rank < np.minimum(k, n_cand)[r]
            ids[r[keep] + s, rank[keep]] = row_ids[rows[keep]]
            dists[r[keep] + s, rank[keep]] = d64[keep]
            for i in np.flatnonzero(over):  # rare: too many survivors, direct float64 search
                cand = self._candidates(probes[s + i])
                kk = min(k, cand.size)
                cols, d = exhaustive_search(base[cand], q[i : i + 1], kk, self.metric)
                ids[s + i, :kk] = row_ids[cand[cols[0]]]
                dists[s + i, :kk] = d[0]
                counters["fallback"] += int(cand.size)
        return counters

    # ---- reporting --------------------------------------------------------------------------

    def list_sizes(self) -> np.ndarray:
        return np.diff(self.list_offsets)

    def memory_bytes(self) -> int:
        extra = self._insert_pos.nbytes + self.list_offsets.nbytes
        if self._scorer is not None:  # centroids + their centred copy for scoring
            extra += 2 * self._scorer.c.nbytes
        return self.store.nbytes() + extra

    def stats(self) -> dict[str, Any]:
        out = super().stats()
        out.update(nlist=self.nlist, nprobe=self.nprobe, trained=self.is_trained)
        if self.kmeans_result is not None:
            r = self.kmeans_result
            out.update(
                train_s=self.train_s,
                train_size=int(r.labels.size),
                kmeans_iterations=r.n_iter,
                kmeans_converged=r.converged,
                kmeans_inertia=r.inertia,
                kmeans_repaired=r.n_repaired,
            )
        out.update(list_size_stats(self.list_sizes()))
        return out


def list_size_stats(sizes: np.ndarray) -> dict[str, float | int]:
    """Cluster-size summary.

    ``imbalance_factor = nlist * sum(s_i^2) / N^2``: 1.0 for perfectly equal lists. A stored
    vector lies in a list of expected size ``sum(s_i^2) / N``, so for queries distributed like
    the data this is the expected number of candidates per probed list relative to a balanced
    index (the same definition as FAISS). ``max_mean_ratio`` is the largest list over the mean.
    """
    n, nlist = int(sizes.sum()), sizes.size
    if n == 0:
        return {"list_empty": nlist}
    mean = n / nlist
    return {
        "list_empty": int((sizes == 0).sum()),
        "list_min": int(sizes.min()),
        "list_max": int(sizes.max()),
        "list_mean": float(mean),
        "list_std": float(sizes.std()),
        "imbalance_factor": float(nlist * np.square(sizes, dtype=np.float64).sum() / n**2),
        "max_mean_ratio": float(sizes.max() / mean),
    }


def _exact_topk(
    query: np.ndarray,
    base: np.ndarray,
    sq_norms: np.ndarray,
    rows: np.ndarray,
    k: int,
    metric: Metric,
    bound: np.ndarray,
    max_candidates: int | None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Exact top-k of one query among ``rows`` (in tie order), with FlatIndex's procedure.

    Returns (top rows, float64 distances, re-ranked count, fallback distance count).
    """
    pool = min(rows.size, k + max(16, k // 4))
    cap = max(k, max_candidates or max(1024, 32 * k))
    d32 = pairwise(query, base[rows], metric, sq_norms[rows])
    r, c, over = certified_survivors(d32, k, pool, cap, bound)
    if over.size:
        cols, d = exhaustive_search(base[rows], query, k, metric)
        return rows[cols[0]], d[0], 0, int(rows.size)
    d64 = exact_distances(query[r], base[rows[c], None, :], metric)[:, 0]
    order = np.lexsort((c, d64))[:k]  # by distance, then column (= insertion order)
    return rows[c[order]], d64[order], int(c.size), 0
