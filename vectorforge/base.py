"""The common interface every index implements.

The benchmark harness, the API and the tests only talk to this interface, so adding a new
index means implementing ``add``, ``batch_search`` and ``memory_bytes``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .distance import normalize
from .storage import VectorStore
from .types import EmptyIndexError, Metric, SearchResult, as_matrix, check_k


class Index(ABC):
    """Abstract base class for all indexes."""

    #: short name used in configs and results
    kind: str = "base"

    def __init__(self, dim: int, metric: Metric | str = Metric.L2) -> None:
        self.dim = int(dim)
        self.metric = Metric.parse(metric)
        self.store = VectorStore(self.dim)

    # ---- public API -------------------------------------------------------------------

    @property
    def ntotal(self) -> int:
        return len(self.store)

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        """Insert vectors (cosine: normalised first). Returns their external ids."""
        x = self._prepare(vectors, "vectors")
        rows_before = self.ntotal
        new_ids = self.store.add(x, ids)
        self._on_add(rows_before, self.ntotal)
        return new_ids

    def search(self, query: np.ndarray, k: int, **params: Any) -> tuple[np.ndarray, np.ndarray]:
        """Search a single query. Returns (ids, distances), each 1-D of length k."""
        q = np.asarray(query)
        if q.ndim != 1:
            raise ValueError(f"search() takes one 1-D query, got shape {q.shape}")
        res = self.batch_search(q[np.newaxis, :], k, **params)
        return res.ids[0], res.distances[0]

    def batch_search(self, queries: np.ndarray, k: int, **params: Any) -> SearchResult:
        """Search many queries at once. See :class:`SearchResult` for the output format."""
        k = check_k(k)
        if self.ntotal == 0:
            raise EmptyIndexError("index is empty; add vectors before searching")
        q = self._prepare(queries, "queries")
        return self._search(q, k, **params)

    @abstractmethod
    def memory_bytes(self) -> int:
        """Bytes held by the index, including the raw vectors."""

    def stats(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dim": self.dim,
            "metric": self.metric.value,
            "ntotal": self.ntotal,
            "raw_vector_bytes": self.ntotal * self.dim * 4,
            "index_bytes": self.memory_bytes(),
        }

    # ---- hooks for subclasses ---------------------------------------------------------

    def _on_add(self, start_row: int, end_row: int) -> None:  # noqa: B027 (optional hook)
        """Called after rows [start_row, end_row) were appended to the store."""

    @abstractmethod
    def _search(self, queries: np.ndarray, k: int, **params: Any) -> SearchResult:
        """Search validated (and, for cosine, normalised) float32 queries."""

    # ---- helpers ----------------------------------------------------------------------

    def _prepare(self, x: np.ndarray, name: str) -> np.ndarray:
        arr = as_matrix(x, self.dim, name)
        if self.metric is Metric.COSINE:
            arr = normalize(arr)
        return arr

    @staticmethod
    def _padded(n_queries: int, k: int) -> tuple[np.ndarray, np.ndarray]:
        ids = np.full((n_queries, k), -1, dtype=np.int64)
        dists = np.full((n_queries, k), np.inf, dtype=np.float32)
        return ids, dists
