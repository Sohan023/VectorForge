"""VectorStore: contiguous float32 storage with external-id mapping.

Vectors live in one pre-allocated ``(capacity, dim)`` float32 matrix that doubles when full,
so appends are amortised O(1) and the live region ``data[:size]`` is always a contiguous view
that can go straight into BLAS or Numba.

Rows are internal positions (0..size-1). Ids are the caller's int64 labels. Indexes work with
rows internally and translate to ids only when returning results.

The id -> row map has three forms, chosen automatically. ``nbytes()`` counts each of them:

* **identity** (default, auto-assigned ids): every id equals its row, so no map is stored;
* **dense array**: the ids are exactly 0..size-1 but rows were reordered (see :meth:`reorder`),
  so an int64 array maps id -> row (8 bytes per vector);
* **dict**: the caller supplied other ids; about 100 bytes per vector.

:meth:`reorder` lets an index lay rows out in the order it scans them (IVF groups each inverted
list contiguously). External ids never change; only rows move.
"""

from __future__ import annotations

import sys

import numpy as np

from .distance import squared_norms
from .types import DuplicateIdError, as_matrix

_INITIAL_CAPACITY = 1024


class VectorStore:
    def __init__(self, dim: int, initial_capacity: int = _INITIAL_CAPACITY) -> None:
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim = int(dim)
        cap = max(1, int(initial_capacity))
        self._data = np.empty((cap, self.dim), dtype=np.float32)
        self._sq_norms = np.empty(cap, dtype=np.float32)
        self._ids = np.empty(cap, dtype=np.int64)
        self._size = 0
        self._id_to_row: dict[int, int] | None = None  # set only for caller-supplied sparse ids
        self._row_of_id: np.ndarray | None = None  # dense ids 0..size-1 after a reorder
        self._next_auto_id = 0

    def __len__(self) -> int:
        return self._size

    @property
    def vectors(self) -> np.ndarray:
        """Live vectors, shape (size, dim). A view: do not modify."""
        return self._data[: self._size]

    @property
    def sq_norms(self) -> np.ndarray:
        """Cached squared L2 norms of the live vectors."""
        return self._sq_norms[: self._size]

    @property
    def ids(self) -> np.ndarray:
        """External ids of the live vectors, aligned with rows."""
        return self._ids[: self._size]

    def add(self, vectors: np.ndarray, ids: np.ndarray | None = None) -> np.ndarray:
        """Append vectors. Returns the external ids assigned (auto-incremented if not given)."""
        x = as_matrix(vectors, self.dim)
        n = x.shape[0]
        new_ids = self._resolve_ids(n, ids)
        self._reserve(self._size + n)
        start, end = self._size, self._size + n
        self._data[start:end] = x
        self._sq_norms[start:end] = squared_norms(x)  # as_matrix guarantees these are finite
        self._ids[start:end] = new_ids
        dense_ids = np.array_equal(new_ids, np.arange(start, end))
        if self._id_to_row is None and not dense_ids:
            self._id_to_row = {i: row for row, i in enumerate(self._ids[:start].tolist())}
            self._row_of_id = None
        if self._id_to_row is not None:
            self._id_to_row.update(zip(new_ids.tolist(), range(start, end), strict=True))
        elif self._row_of_id is not None:
            self._row_of_id = np.concatenate([self._row_of_id, np.arange(start, end)])
        self._size = end
        self._next_auto_id = max(self._next_auto_id, int(new_ids.max()) + 1)
        return new_ids

    def rows_for(self, ids: np.ndarray) -> np.ndarray:
        """Translate external ids to rows. Raises KeyError for unknown ids."""
        arr = np.atleast_1d(np.asarray(ids, dtype=np.int64))
        if self._id_to_row is None:
            unknown = arr[(arr < 0) | (arr >= self._size)]
            if unknown.size:
                raise KeyError(int(unknown[0]))
            return arr.copy() if self._row_of_id is None else self._row_of_id[arr]
        return np.array([self._id_to_row[int(i)] for i in arr], dtype=np.int64)

    def get(self, ids: np.ndarray) -> np.ndarray:
        """Return copies of the vectors with the given external ids."""
        return self._data[self.rows_for(ids)].copy()

    def contains(self, ext_id: int) -> bool:
        if self._id_to_row is None:
            return 0 <= int(ext_id) < self._size
        return int(ext_id) in self._id_to_row

    def nbytes(self) -> int:
        """Bytes of the live vectors, norms and ids, plus an estimate of the id map if one exists.

        Spare capacity is excluded (see :meth:`allocated_bytes`). The id map estimate counts the
        dict table and its two int objects per entry.
        """
        n = self._size
        total = n * (self.dim * 4 + 4 + 8)
        if self._id_to_row is not None:
            total += sys.getsizeof(self._id_to_row) + 2 * 32 * len(self._id_to_row)
        if self._row_of_id is not None:
            total += self._row_of_id.nbytes
        return total

    def reorder(self, order: np.ndarray) -> None:
        """Move rows so that new row ``i`` holds what was row ``order[i]``. Ids are unchanged.

        ``order`` must be a permutation of ``0..size-1``. Takes O(size * dim) time and briefly
        needs one extra copy of the vectors.
        """
        order = np.asarray(order, dtype=np.int64)
        n = self._size
        if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
            raise ValueError("order must be a permutation of the current rows")
        self._data[:n] = self._data[order]
        self._sq_norms[:n] = self._sq_norms[order]
        self._ids[:n] = self._ids[order]
        ids = self._ids[:n]
        if self._id_to_row is not None:
            self._id_to_row = dict(zip(ids.tolist(), range(n), strict=True))
        elif np.array_equal(ids, np.arange(n)):
            self._row_of_id = None  # back to the identity layout
        else:
            self._row_of_id = np.empty(n, dtype=np.int64)
            self._row_of_id[ids] = np.arange(n)

    def allocated_bytes(self) -> int:
        """Bytes allocated including spare capacity."""
        return self._data.nbytes + self._sq_norms.nbytes + self._ids.nbytes

    def _resolve_ids(self, n: int, ids: np.ndarray | None) -> np.ndarray:
        if ids is None:
            return np.arange(self._next_auto_id, self._next_auto_id + n, dtype=np.int64)
        arr = np.asarray(ids)
        if arr.shape != (n,):
            raise ValueError(f"ids must have shape ({n},), got {arr.shape}")
        if not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(f"ids must be integers, got dtype {arr.dtype}")
        arr = arr.astype(np.int64)
        if np.any(arr < 0):
            raise ValueError("ids must be non-negative (-1 is reserved for padding)")
        if np.unique(arr).size != n:
            raise DuplicateIdError("ids contain duplicates within the batch")
        if self._id_to_row is None:
            clash = arr[arr < self._size].tolist()
        else:
            clash = [int(i) for i in arr if int(i) in self._id_to_row]
        if clash:
            raise DuplicateIdError(f"ids already present: {clash[:5]}")
        return arr

    def _reserve(self, needed: int) -> None:
        cap = self._data.shape[0]
        if needed <= cap:
            return
        # Doubling keeps repeated small appends amortised O(1); one large add is sized exactly,
        # so a bulk load does not reserve up to 2x the memory it needs.
        new_cap = max(needed, 2 * cap)
        for name in ("_data", "_sq_norms", "_ids"):
            old = getattr(self, name)
            new = np.empty((new_cap, *old.shape[1:]), dtype=old.dtype)
            new[: self._size] = old[: self._size]
            setattr(self, name, new)
