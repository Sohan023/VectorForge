"""VectorForge: a vector search engine built from scratch."""

from __future__ import annotations

from typing import Any

from .base import Index
from .flat import FlatIndex
from .hnsw import HNSWIndex
from .ivf import IVFIndex, NotTrainedError
from .types import (
    DimensionMismatchError,
    DuplicateIdError,
    EmptyIndexError,
    Metric,
    SearchResult,
    VectorForgeError,
)

__version__ = "0.1.0"

_REGISTRY: dict[str, type[Index]] = {
    FlatIndex.kind: FlatIndex,
    IVFIndex.kind: IVFIndex,
    HNSWIndex.kind: HNSWIndex,
}


def register_index(cls: type[Index]) -> type[Index]:
    """Make an index type available to :func:`make_index` (and therefore to configs)."""
    _REGISTRY[cls.kind] = cls
    return cls


def make_index(kind: str, dim: int, metric: Metric | str = Metric.L2, **params: Any) -> Index:
    """Create an index by name, e.g. ``make_index("flat", 128, "l2")``."""
    try:
        cls = _REGISTRY[kind]
    except KeyError as exc:
        raise ValueError(f"unknown index kind {kind!r}; available: {sorted(_REGISTRY)}") from exc
    return cls(dim, metric, **params)


__all__ = [
    "DimensionMismatchError",
    "DuplicateIdError",
    "EmptyIndexError",
    "FlatIndex",
    "HNSWIndex",
    "IVFIndex",
    "Index",
    "Metric",
    "NotTrainedError",
    "SearchResult",
    "VectorForgeError",
    "make_index",
    "register_index",
]
