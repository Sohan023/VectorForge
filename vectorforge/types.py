"""Shared types, exceptions and input validation.

Distance convention used across VectorForge: **smaller means closer** for every metric.

* ``L2``     -> squared Euclidean distance ``||q - x||^2`` (same ranking as Euclidean distance;
  use :func:`vectorforge.distance.euclidean` or ``np.sqrt`` for the Euclidean value itself)
* ``IP``     -> negative inner product ``-<q, x>``
* ``COSINE`` -> cosine distance ``1 - cos(q, x)`` (vectors are L2-normalised on insert/query)

Using one convention means every index can share the same top-k logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

#: Largest accepted squared norm: a quarter of the float32 maximum, so the L2 expansion
#: ||q||^2 - 2<q,x> + ||x||^2 can never overflow for two accepted vectors.
MAX_SQUARED_NORM = float(np.finfo(np.float32).max) / 4


class Metric(StrEnum):
    L2 = "l2"
    IP = "ip"
    COSINE = "cosine"

    @classmethod
    def parse(cls, value: Metric | str) -> Metric:
        if isinstance(value, Metric):
            return value
        try:
            return cls(str(value).lower())
        except ValueError as exc:
            allowed = ", ".join(m.value for m in cls)
            raise ValueError(f"unknown metric {value!r}; expected one of: {allowed}") from exc


class VectorForgeError(Exception):
    """Base class for all VectorForge errors."""


class DimensionMismatchError(VectorForgeError, ValueError):
    """A vector's dimension does not match the index dimension."""


class EmptyIndexError(VectorForgeError):
    """A search was attempted on an index that holds no vectors."""


class DuplicateIdError(VectorForgeError, ValueError):
    """An external id was inserted twice."""


@dataclass(frozen=True)
class SearchResult:
    """Result of a batch search.

    ids:       int64 array (n_queries, k). ``-1`` marks padding when k > number of vectors.
    distances: float32 array (n_queries, k), sorted ascending per row. ``inf`` marks padding.
    ndis:      total number of query-to-vector distance computations performed
               (a hardware-independent cost measure).
    counters:  ``ndis`` split by stage, e.g. ``{"centroid": ..., "screen": ..., "rerank": ...,
               "fallback": ...}``. The values always sum to ``ndis``.
    stats:     other totals over the batch that are not distance computations, e.g.
               ``{"hops": ...}`` (HNSW nodes expanded).
    """

    ids: np.ndarray
    distances: np.ndarray
    ndis: int
    counters: dict[str, int] = field(default_factory=dict)
    stats: dict[str, int] = field(default_factory=dict)


def as_matrix(x: np.ndarray, dim: int | None = None, name: str = "vectors") -> np.ndarray:
    """Validate and convert input to a C-contiguous float32 matrix of shape (n, d).

    A 1-D input is treated as a single vector. Raises on wrong rank, wrong dimension,
    empty input, or non-finite values.
    """
    arr = np.asarray(x)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or np.iscomplexobj(arr):
        raise TypeError(f"{name} must be real numeric, got dtype {arr.dtype}")
    if dim is not None and arr.shape[1] != dim:
        raise DimensionMismatchError(f"{name} have dimension {arr.shape[1]}, index expects {dim}")
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contain NaN or infinite values")
    # Keep ||q||^2 + 2|<q,x>| + ||x||^2 finite in float32 for any pair of accepted vectors.
    sq = np.einsum("ij,ij->i", arr, arr)
    if not (np.isfinite(sq).all() and sq.max() <= MAX_SQUARED_NORM):
        raise ValueError(f"{name} are too large: squared norm must be <= {MAX_SQUARED_NORM:.3g}")
    return arr


def check_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return int(k)
