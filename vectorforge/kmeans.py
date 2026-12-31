"""K-Means clustering from scratch: K-Means++ seeding, Lloyd iterations, empty-cluster repair.

Two objectives are supported:

* ``"l2"`` (Euclidean K-Means): minimise the sum of squared distances to the nearest centroid.
* ``"spherical"`` (for cosine): inputs and centroids are unit vectors; minimise
  ``sum(1 - <x, c>)``, i.e. maximise cosine similarity. The update step is the normalised mean.

Numerical choices
-----------------
* **Centring (L2 only).** Distances are computed on ``x - mean``. L2 distances do not change,
  but the float32 expansion ``||x||^2 - 2<x,c> + ||c||^2`` then works with small norms, so its
  cancellation error stays small even when the data sits far from the origin (the failure mode
  measured in Module 1).
* **Assignment** uses that float32 expansion through one BLAS GEMM per chunk; chunks are sized
  so the ``(rows, k)`` distance block stays within ``max_chunk_bytes``.
* **Inertia** is recomputed directly from differences and summed in float64, so the reported
  objective does not carry the expansion's rounding error.
* **Means** are accumulated in float64.

With exact arithmetic every Lloyd step is non-increasing in inertia, and the empty-cluster
repair below keeps that property. Float32 assignment can in principle pick a centroid that is
worse by a rounding error, so tests allow a relative tolerance of 1e-6.

Empty clusters
--------------
After an assignment, every empty cluster takes the point that is currently farthest from its
centroid (largest contribution to inertia), taken only from clusters with at least two points.
That point becomes the new centroid, so its own cost drops to zero and inertia cannot increase.
If every point already coincides with its centroid (fewer distinct points than clusters), the
remaining clusters stay empty and this is reported in ``n_empty``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .types import as_matrix

DEFAULT_CHUNK_BYTES = 64 * 1024 * 1024
OBJECTIVES = ("l2", "spherical")


@dataclass
class KMeansResult:
    centroids: np.ndarray  # (k, d) float32
    labels: np.ndarray  # (n,) int64, assignment of the training points to the final centroids
    inertia: float  # objective at the final centroids
    inertia_history: list[float] = field(default_factory=list)  # after each assignment step
    n_iter: int = 0  # Lloyd iterations run (each = assignment + update)
    converged: bool = False
    n_empty: int = 0  # clusters still empty at the end
    n_repaired: int = 0  # empty-cluster repairs performed over all iterations


def kmeans(
    x: np.ndarray,
    k: int,
    *,
    objective: str = "l2",
    max_iter: int = 25,
    tol: float = 1e-4,
    seed: int = 0,
    sample_size: int | None = None,
    max_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> KMeansResult:
    """Cluster ``x`` into ``k`` groups.

    Args:
        objective: ``"l2"`` or ``"spherical"`` (rows of ``x`` must then be unit vectors).
        max_iter: maximum number of Lloyd iterations.
        tol: stop when inertia improves by less than ``tol`` relative to the previous value.
        seed: seeds K-Means++ and the training sample; equal seeds give equal results.
        sample_size: train on a seeded random sample of this many rows (``None``: all rows).
            The returned labels then refer to the sample.
    """
    x = as_matrix(x, name="training vectors")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    if isinstance(k, bool) or not isinstance(k, int | np.integer) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if tol < 0:
        raise ValueError(f"tol must be >= 0, got {tol}")
    rng = np.random.default_rng(seed)
    if sample_size is not None and sample_size < x.shape[0]:
        if sample_size < 1:
            raise ValueError(f"sample_size must be >= 1, got {sample_size}")
        x = x[np.sort(rng.choice(x.shape[0], size=sample_size, replace=False))]
    n = x.shape[0]
    if k > n:
        raise ValueError(f"cannot form {k} clusters from {n} training vectors")
    if objective == "spherical":
        norms = np.linalg.norm(x.astype(np.float64), axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError("spherical K-Means needs unit-length training vectors")

    shift = x.mean(axis=0, dtype=np.float64) if objective == "l2" else None
    xs = (x - shift).astype(np.float32) if shift is not None else x
    centroids = _kmeans_plus_plus(xs, k, objective, rng, max_chunk_bytes)

    history: list[float] = []
    converged, n_repaired = False, 0
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 (``it`` is reported after the loop)
        labels, _ = _assign(xs, centroids, objective, max_chunk_bytes)
        cost = _point_costs(xs, centroids, labels, objective, max_chunk_bytes)
        n_repaired += _repair_empty(xs, centroids, labels, cost, k)
        inertia = float(cost.sum())  # cost already reflects the repair
        history.append(inertia)
        prev = history[-2] if len(history) > 1 else None
        if prev is not None and prev - inertia <= tol * max(prev, np.finfo(np.float64).tiny):
            converged = True
            break
        centroids = _update(xs, labels, centroids, k, objective)
    else:
        labels, _ = _assign(xs, centroids, objective, max_chunk_bytes)

    # On convergence the loop stops right after an assignment; otherwise the else-branch
    # re-assigned after the last update. Either way, labels match the final centroids.
    final_labels = labels
    cost = _point_costs(xs, centroids, final_labels, objective, max_chunk_bytes)
    sizes = np.bincount(final_labels, minlength=k)
    out = centroids.astype(np.float64)
    if shift is not None:
        out += shift
    return KMeansResult(
        centroids=out.astype(np.float32),
        labels=final_labels,
        inertia=float(cost.sum()),
        inertia_history=history,
        n_iter=it,
        converged=converged,
        n_empty=int((sizes == 0).sum()),
        n_repaired=n_repaired,
    )


class CentroidScorer:
    """Ranks centroids for query rows; precomputes everything that depends only on centroids.

    ``metric``: ``"l2"`` (squared distance, computed on data shifted by the centroid mean so the
    float32 expansion stays accurate far from the origin), ``"ip"`` (largest inner product) or
    ``"spherical"`` (largest inner product of unit vectors). Ties go to the lowest index.
    """

    def __init__(self, centroids: np.ndarray, metric: str = "l2") -> None:
        if metric not in ("l2", "ip", "spherical"):
            raise ValueError(f"unknown centroid metric {metric!r}")
        self.metric = metric
        self.k = centroids.shape[0]
        self.shift = centroids.mean(axis=0, dtype=np.float64) if metric == "l2" else None
        if self.shift is not None:
            self.c = (centroids - self.shift).astype(np.float32)
            self.c_sq: np.ndarray | None = np.einsum("ij,ij->i", self.c, self.c)
        else:
            self.c = np.ascontiguousarray(centroids, dtype=np.float32)
            self.c_sq = None

    def nearest(
        self, x: np.ndarray, n: int = 1, max_chunk_bytes: int = DEFAULT_CHUNK_BYTES
    ) -> np.ndarray:
        """Indices of the ``n`` best centroids per row, best first, shape (rows, n)."""
        k = self.k
        n = min(n, k)
        out = np.empty((x.shape[0], n), dtype=np.int64)
        step = _rows_per_chunk(k, max_chunk_bytes)
        for s in range(0, x.shape[0], step):
            xc = x[s : s + step]
            if self.shift is not None:
                xc = (xc - self.shift).astype(np.float32)
            d = _scores(xc, self.c, self.c_sq)
            if n == 1:
                out[s : s + step, 0] = np.argmin(d, axis=1)
                continue
            if n < k:
                partition = np.argpartition(d, n, axis=1)[:, : n + 1]
                part = partition[:, :n]
                pd = np.take_along_axis(d, partition, axis=1)
                # argpartition may choose arbitrary ties at the boundary. For rows with
                # excluded ties, use a stable sort so every nprobe is a prefix of the next.
                tied = pd[:, :n].max(axis=1) == pd[:, n]
                part[tied] = np.argsort(d[tied], axis=1, kind="stable")[:, :n]
            else:
                part = np.tile(np.arange(k), (len(d), 1))
            pd = np.take_along_axis(d, part, axis=1)
            order = np.lexsort((part, pd), axis=1)  # by score, then lowest centroid index
            out[s : s + step] = np.take_along_axis(part, order, axis=1)
        return out


def nearest_centroids(
    x: np.ndarray,
    centroids: np.ndarray,
    n: int = 1,
    *,
    metric: str = "l2",
    max_chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> np.ndarray:
    """Indices of the ``n`` best centroids for each row of ``x`` (see :class:`CentroidScorer`)."""
    return CentroidScorer(centroids, metric).nearest(x, n, max_chunk_bytes)


# ---- internals ---------------------------------------------------------------------------


def _rows_per_chunk(k: int, max_chunk_bytes: int) -> int:
    return max(1, max_chunk_bytes // (k * 4 * 2))  # distance block + argmin/partition work


def _scores(x: np.ndarray, c: np.ndarray, c_sq: np.ndarray | None) -> np.ndarray:
    """Smaller-is-better score of every centroid for every row (float32, BLAS)."""
    d = x @ c.T
    if c_sq is None:  # inner product / spherical: maximise <x, c>
        np.negative(d, out=d)
        return d
    d *= -2.0  # ||x||^2 is constant per row, so it is not needed to rank centroids
    d += c_sq[None, :]
    return d


def _assign(
    x: np.ndarray, c: np.ndarray, objective: str, max_chunk_bytes: int
) -> tuple[np.ndarray, int]:
    labels = nearest_centroids(
        x, c, 1, metric="spherical" if objective == "spherical" else "l2",
        max_chunk_bytes=max_chunk_bytes,
    )[:, 0]
    return labels, x.shape[0] * c.shape[0]


def _point_costs(
    x: np.ndarray, c: np.ndarray, labels: np.ndarray, objective: str, max_chunk_bytes: int
) -> np.ndarray:
    """Per-point objective, computed directly (no expansion) and in float64."""
    out = np.empty(x.shape[0], dtype=np.float64)
    step = max(1, max_chunk_bytes // (x.shape[1] * 8 * 2))
    for s in range(0, x.shape[0], step):
        xc = x[s : s + step].astype(np.float64)
        cc = c[labels[s : s + step]].astype(np.float64)
        if objective == "l2":
            diff = xc - cc
            out[s : s + step] = np.einsum("ij,ij->i", diff, diff)
        else:
            out[s : s + step] = 1.0 - np.einsum("ij,ij->i", xc, cc)
    return out


def _kmeans_plus_plus(
    x: np.ndarray, k: int, objective: str, rng: np.random.Generator, max_chunk_bytes: int
) -> np.ndarray:
    """K-Means++ seeding (Arthur & Vassilvitskii, 2007).

    The first centre is a uniformly random point; each next centre is drawn with probability
    proportional to the point's current cost (squared distance, or 1 - cos, to its nearest
    chosen centre). Points that coincide with a chosen centre have cost 0 and are never drawn
    again; if every remaining cost is 0, a random point is used (fewer distinct points than k).
    """
    n, d = x.shape
    centres = np.empty((k, d), dtype=np.float32)
    centres[0] = x[rng.integers(n)]
    x_sq = np.einsum("ij,ij->i", x, x) if objective == "l2" else None
    best = _cost_to(x, x_sq, centres[0], objective)
    for j in range(1, k):
        total = float(best.sum())
        if total > 0:
            cdf = np.cumsum(best)
            idx = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
            idx = min(idx, n - 1)
        else:
            idx = int(rng.integers(n))
        centres[j] = x[idx]
        np.minimum(best, _cost_to(x, x_sq, centres[j], objective), out=best)
    return centres


def _cost_to(x: np.ndarray, x_sq: np.ndarray | None, c: np.ndarray, objective: str) -> np.ndarray:
    """Cost of every row against one centre, float64, clipped at 0 (one GEMV)."""
    dot = (x @ c).astype(np.float64)
    if x_sq is None:
        cost = 1.0 - dot
    else:
        cost = x_sq.astype(np.float64) - 2.0 * dot + float(np.dot(c.astype(np.float64), c))
    np.maximum(cost, 0.0, out=cost)
    return cost


def _repair_empty(
    x: np.ndarray, c: np.ndarray, labels: np.ndarray, cost: np.ndarray, k: int
) -> int:
    """Give each empty cluster the costliest point of a cluster with >= 2 points (in place)."""
    sizes = np.bincount(labels, minlength=k)
    empty = np.flatnonzero(sizes == 0)
    if empty.size == 0:
        return 0
    repaired = 0
    order = np.argsort(-cost, kind="stable")
    pos = 0
    for e in empty:
        while pos < order.size and (cost[order[pos]] <= 0 or sizes[labels[order[pos]]] < 2):
            pos += 1
        if pos == order.size:
            break  # every remaining point sits on its centroid
        p = order[pos]
        pos += 1
        sizes[labels[p]] -= 1
        labels[p] = e
        sizes[e] = 1
        c[e] = x[p]
        cost[p] = 0.0
        repaired += 1
    return repaired


def _update(
    x: np.ndarray, labels: np.ndarray, old: np.ndarray, k: int, objective: str
) -> np.ndarray:
    """Centroid = mean of its points (float64 sums); empty clusters keep their old centroid."""
    # One weighted bincount per dimension (float64 accumulation). Measured on SIFT 100K, k=1024:
    # 103 ms, against 1,429 ms for np.add.at and 131 ms for a sort + reduceat.
    sums = np.stack(
        [np.bincount(labels, weights=x[:, j], minlength=k) for j in range(x.shape[1])], axis=1
    )
    counts = np.bincount(labels, minlength=k)
    new = old.astype(np.float64)
    nz = counts > 0
    new[nz] = sums[nz] / counts[nz, None]
    if objective == "spherical":
        norms = np.linalg.norm(new, axis=1)
        ok = nz & (norms > 0)
        new[ok] /= norms[ok, None]
        new[~ok] = old[~ok]  # a zero mean (antipodal points) keeps the previous direction
    return new.astype(np.float32)
