"""HNSW: Hierarchical Navigable Small World graphs (Malkov & Yashunin, 2018), from scratch.

Structure
---------
Every vector is a graph node whose id is its row in the shared :class:`VectorStore`. HNSW never
reorders the store (unlike IVF), so a node id stays valid for the life of the index, including
when the store grows and reallocates. External ids are translated only when results are returned.

Each node gets a random level ``L = floor(-ln(U) / ln(M))`` (seeded, ``U`` uniform in (0, 1]), so
about a fraction ``1/M`` of the nodes of each layer also appear on the layer above. On layer 0 a
node keeps at most ``M0 = 2M`` links, on higher layers at most ``M``. Links are stored in compact
int32 arrays (see :mod:`vectorforge._hnsw_kernels`): a fixed ``(n, M0)`` block for layer 0, and a
shared pool with one ``M``-wide row per upper layer of each node, so the ~94% of nodes that live
only on layer 0 (M = 16) carry no upper-layer storage. There is no dense adjacency matrix.

Insertion (Algorithm 1)
-----------------------
Greedy descent from the entry point through the layers above the new node's level, then on each
layer from ``min(level, top)`` down to 0: a best-first search with ``ef_construction`` results,
``M`` neighbours chosen with the diversity heuristic (Algorithm 4), links added in both
directions, and any neighbour that exceeds its degree limit re-selected with the same heuristic.
Pruning can drop a back-link, so edges are not always reciprocal; that is normal HNSW behaviour.
A node with a level above the current top becomes the new entry point.

Search (Algorithms 2 and 5)
---------------------------
Greedy descent to layer 1, then a best-first search of layer 0 with ``ef = max(ef_search, k)``
results (candidate min-heap, bounded result max-heap, epoch-marked visited array). The ``ef``
results are re-ranked with direct float64 distances and ordered by (distance, row), the same
definitions and tie rule as :class:`FlatIndex`. The returned distances are therefore accurate,
but the result is still approximate: a true neighbour the search never reached is missing, and
a larger ``ef_search`` raises recall without guaranteeing it reaches 1.

Exact duplicates
----------------
A vector identical to a node that its layer-0 insertion search finds becomes an *alias* of that
node rather than a graph node (see :mod:`vectorforge._hnsw_kernels`). Without this, the
diversity heuristic keeps at most one copy per neighbour list, and in a test with 50 copies of
each of 40 points 19% of the vectors, including every copy of one point, had no incoming link
and could never be returned. Aliases are returned with their node, ordered by row.

Distance counters: ``descent`` (entry point and upper layers), ``layer0`` (best-first search),
``rerank`` (float64 re-rank of the found nodes). ``SearchResult.stats`` adds ``hops``
(expanded layer-0 nodes) and ``candidates`` (re-ranked nodes plus their aliases).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import numpy as np

from .base import Index
from .types import Metric, SearchResult, VectorForgeError

_MAX_LEVEL = 30  # P(level > 30) = M^-30: never reached in practice, keeps int8 levels safe
_MAX_NODES = int(np.iinfo(np.int32).max)
_METRIC_CODE = {Metric.L2: 0, Metric.IP: 1, Metric.COSINE: 2}


def _int_param(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


class HNSWIndex(Index):
    kind = "hnsw"

    def __init__(
        self,
        dim: int,
        metric: Metric | str = Metric.L2,
        *,
        M: int = 16,  # noqa: N803 (the paper's name)
        ef_construction: int = 200,
        ef_search: int = 64,
        seed: int = 0,
    ) -> None:
        """
        Args:
            M: links per node on layers >= 1 (``2*M`` on layer 0). Larger M: higher recall and
                memory, slower build.
            ef_construction: result-list size of the searches that choose a new node's links.
                Values below ``M`` are raised to ``M``.
            ef_search: default result-list size of a query (``search(..., ef_search=n)``
                overrides it). The effective value is ``max(ef_search, k)``.
            seed: seeds the level generator. Equal seeds and insertion order give equal graphs.
        """
        super().__init__(dim, metric)
        self.M = _int_param("M", M, 2)
        self.M0 = 2 * self.M
        self.ef_construction = _int_param("ef_construction", ef_construction, 1)
        self.ef_search = _int_param("ef_search", ef_search, 1)
        self.seed = int(seed)
        self._ml = 1.0 / math.log(self.M)
        self._rng = np.random.default_rng(self.seed)
        self._lock = threading.Lock()  # the visited array and epoch are shared by all searches

        cap = 0
        self._levels = np.empty(cap, dtype=np.int8)
        self._nbr0 = np.empty((cap, self.M0), dtype=np.int32)
        self._deg0 = np.empty(cap, dtype=np.int32)
        self._up_off = np.empty(cap, dtype=np.int32)  # first upper-layer row of a node, or -1
        self._alias_of = np.empty(cap, dtype=np.int32)  # node an exact duplicate points to, or -1
        self._alias_next = np.empty(cap, dtype=np.int32)  # next alias of the same node, or -1
        self._up_nbr = np.empty((0, self.M), dtype=np.int32)
        self._up_deg = np.empty(0, dtype=np.int32)
        self._pool_used = 0
        self._visited = np.zeros(cap, dtype=np.uint32)
        self._epoch = 0
        self._state = np.array([-1, -1], dtype=np.int64)  # [entry row, top level]
        self.build_ndis = 0
        self.n_aliases = 0
        self.build_s = 0.0

    # ---- construction ---------------------------------------------------------------------

    @property
    def entry_point(self) -> int:
        """Row of the entry node (-1 when empty)."""
        return int(self._state[0])

    @property
    def max_level(self) -> int:
        return int(self._state[1])

    def warm_up(self) -> None:
        """Compile (or load from cache) the kernels on a tiny graph, outside any timing."""
        tiny = HNSWIndex(4, self.metric, M=2, ef_construction=4, ef_search=4)
        x = np.random.default_rng(0).normal(size=(16, 4)).astype(np.float32) + 1.0
        tiny.add(x)
        tiny.batch_search(x[:2], 2)

    def _on_add(self, start_row: int, end_row: int) -> None:
        from . import _hnsw_kernels as kern  # lazy: importing Numba costs ~0.5 s

        if end_row > _MAX_NODES:
            raise VectorForgeError(f"HNSWIndex holds at most {_MAX_NODES} vectors")
        n_new = end_row - start_row
        # Drawing levels for each batch in turn gives the same sequence as one bulk draw, so the
        # graph does not depend on how the inserts were batched.
        u = 1.0 - self._rng.random(n_new)  # (0, 1]
        levels = np.minimum(np.floor(-np.log(u) * self._ml), _MAX_LEVEL).astype(np.int8)
        self._reserve_nodes(end_row)
        self._levels[start_row:end_row] = levels
        offsets = np.full(n_new, -1, dtype=np.int64)
        upper = levels > 0
        if upper.any():
            rows_needed = levels[upper].astype(np.int64)
            offsets[upper] = self._pool_used + np.cumsum(rows_needed) - rows_needed
            self._reserve_pool(self._pool_used + int(rows_needed.sum()))
            self._pool_used += int(rows_needed.sum())
        self._up_off[start_row:end_row] = offsets
        counters = np.zeros(2, dtype=np.int64)
        t0 = time.perf_counter()
        with self._lock:
            self._epoch = kern.insert_nodes(
                start_row, end_row, self.store.vectors, _METRIC_CODE[self.metric], self._levels,
                self._nbr0, self._deg0, self._up_off, self._up_nbr, self._up_deg,
                self._alias_of, self._alias_next, self.M, self.M0,
                max(self.ef_construction, self.M), self._state, self._visited, self._epoch,
                counters,
            )
        self.build_s += time.perf_counter() - t0
        self.build_ndis += int(counters[0])
        self.n_aliases += int(counters[1])

    def _reserve_nodes(self, needed: int) -> None:
        cap = self._levels.shape[0]
        if needed <= cap:
            return
        new_cap = max(needed, 2 * cap)
        n = cap
        for name, fill in (("_levels", 0), ("_nbr0", -1), ("_deg0", 0), ("_up_off", -1),
                           ("_alias_of", -1), ("_alias_next", -1)):
            old = getattr(self, name)
            new = np.full((new_cap, *old.shape[1:]), fill, dtype=old.dtype)
            new[:n] = old[:n]
            setattr(self, name, new)
        self._visited = np.zeros(new_cap, dtype=np.uint32)  # epochs only grow, so zeros are fresh

    def _reserve_pool(self, needed: int) -> None:
        cap = self._up_nbr.shape[0]
        if needed <= cap:
            return
        new_cap = max(needed, 2 * cap, 64)
        nbr = np.full((new_cap, self.M), -1, dtype=np.int32)
        deg = np.zeros(new_cap, dtype=np.int32)
        nbr[:cap], deg[:cap] = self._up_nbr, self._up_deg
        self._up_nbr, self._up_deg = nbr, deg

    # ---- search -------------------------------------------------------------------------------

    def _search(self, queries: np.ndarray, k: int, **params: Any) -> SearchResult:
        from . import _hnsw_kernels as kern

        ef = _int_param("ef_search", params.pop("ef_search", self.ef_search), 1)
        if params:
            raise TypeError(f"HNSWIndex.search takes only ef_search, got {sorted(params)}")
        ef = max(ef, k)
        nq = queries.shape[0]
        ids = np.empty((nq, k), dtype=np.int64)
        dists = np.empty((nq, k), dtype=np.float32)
        total = np.zeros(5, dtype=np.int64)
        with self._lock:
            self._epoch = kern.search_batch(
                queries, self.store.vectors, self.store.ids, _METRIC_CODE[self.metric],
                self._nbr0, self._deg0, self._up_off, self._up_nbr, self._up_deg,
                self._alias_next, int(self._state[0]), int(self._state[1]), ef, k,
                self._visited, self._epoch, ids, dists, total,
            )
        t = total.tolist()
        counters = {"descent": t[0], "layer0": t[1], "rerank": t[2]}
        return SearchResult(
            ids, dists, ndis=t[0] + t[1] + t[2], counters=counters,
            stats={"hops": t[3], "candidates": t[4]},
        )

    # ---- inspection and reporting ---------------------------------------------------------------

    def neighbors(self, node: int, layer: int = 0) -> np.ndarray:
        """Links of a node (by row) on a layer; empty if the node is not on that layer."""
        if not 0 <= node < self.ntotal:
            raise IndexError(f"node {node} out of range")
        if layer == 0:
            return self._nbr0[node, : self._deg0[node]].copy()
        if layer > self._levels[node]:
            return np.empty(0, dtype=np.int32)
        s = self._up_off[node] + layer - 1
        return self._up_nbr[s, : self._up_deg[s]].copy()

    def levels(self) -> np.ndarray:
        """Level of every row (aliases have level 0 and no links)."""
        return self._levels[: self.ntotal].copy()

    def aliases(self) -> np.ndarray:
        """For every row, the node it duplicates exactly, or -1 for graph nodes."""
        return self._alias_of[: self.ntotal].copy()

    def layer_sizes(self) -> np.ndarray:
        """Number of graph nodes on each layer (layer 0 holds every non-alias row)."""
        nodes = self._alias_of[: self.ntotal] < 0
        counts = np.bincount(self._levels[: self.ntotal][nodes].astype(np.int64))
        return np.cumsum(counts[::-1])[::-1]

    def reachable_from_entry(self) -> np.ndarray:
        """Rows reachable from the entry point along layer-0 links (an alias with its node)."""
        n = self.ntotal
        seen = np.zeros(n, dtype=bool)
        if n == 0:
            return seen
        seen[self.entry_point] = True
        frontier = np.array([self.entry_point])
        cols = np.arange(self.M0)
        while frontier.size:
            nb = self._nbr0[frontier]
            nb = nb[cols[None, :] < self._deg0[frontier][:, None]]
            nb = np.unique(nb[~seen[nb]])
            seen[nb] = True
            frontier = nb
        alias = self._alias_of[:n]
        dup = alias >= 0
        seen[dup] = seen[alias[dup]]
        return seen

    def graph_bytes(self) -> int:
        """Bytes of the graph itself (links, degrees, levels, offsets, visited marks)."""
        n = self.ntotal
        # layer-0 links, degree, level, upper offset, visited mark, alias link and chain
        per_node = self.M0 * 4 + 4 + 1 + 4 + 4 + 4 + 4
        return n * per_node + self._pool_used * (self.M * 4 + 4)

    def memory_bytes(self) -> int:
        return self.store.nbytes() + self.graph_bytes()

    def stats(self) -> dict[str, Any]:
        out = super().stats()
        n = self.ntotal
        out.update(M=self.M, ef_construction=self.ef_construction, ef_search=self.ef_search,
                   seed=self.seed, graph_bytes=self.graph_bytes())
        if n == 0:
            return out
        nodes = self._alias_of[:n] < 0
        deg0 = self._deg0[:n]
        indeg = np.bincount(self._nbr0[:n][np.arange(self.M0)[None, :] < deg0[:, None]],
                            minlength=n)
        indeg[~nodes] = 1  # aliases are reached through their node, not through links
        reach = self.reachable_from_entry()
        deg0 = deg0[nodes]
        out.update(
            build_s=self.build_s,
            build_ndis=self.build_ndis,
            aliases=self.n_aliases,
            max_level=self.max_level,
            entry_point=self.entry_point,
            layer_sizes=self.layer_sizes().tolist(),
            degree0_mean=float(deg0.mean()),
            degree0_min=int(deg0.min()),
            degree0_max=int(deg0.max()),
            degree0_hist=np.bincount(deg0, minlength=self.M0 + 1).tolist(),
            in_degree0_zero=int((indeg == 0).sum()) - int(indeg[self.entry_point] == 0),
            layer0_reachable=float(reach.mean()),
            layer0_unreachable=int(n - reach.sum()),
        )
        return out
