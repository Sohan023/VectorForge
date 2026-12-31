"""Numba kernel for IVF candidate screening (imported lazily by :mod:`vectorforge.ivf`).

For each query it walks the probed inverted lists, computes float32 screening distances
straight from the stored vectors (no gathered copy), and keeps every candidate that passes the
same certified threshold as :func:`vectorforge.flat.certified_survivors`. The float64 re-rank
of the survivors stays in NumPy (``exact_distances``), so the final distances and tie order are
computed by exactly the same code as :class:`FlatIndex`.

The float32 dot product is compiled with re-association allowed so it vectorises. The screening
error bound holds for any summation order (Higham §3.1), and contraction to FMA only reduces
the rounding error, so the bound is still valid.
"""

from __future__ import annotations

import numpy as np
from numba import njit

L2, IP, COSINE = 0, 1, 2


@njit(cache=True, fastmath={"reassoc", "contract"})
def _dot(a, b):  # pragma: no cover - compiled
    acc = np.float32(0.0)
    for t in range(a.shape[0]):
        acc += a[t] * b[t]
    return acc


@njit(cache=True)
def screen_candidates(
    queries, q_sq, base, sq_norms, offsets, probes, k, metric, bound, cap,
    surv_rows, surv_count, cand_count, over,
):  # pragma: no cover - compiled
    """Fill ``surv_rows[i, :surv_count[i]]`` with the surviving rows of query ``i``.

    List ``l`` occupies rows ``offsets[l]:offsets[l + 1]`` of ``base`` (IVF stores each list
    contiguously), so candidates are read as contiguous ranges. ``cand_count[i]`` is the number
    of candidates screened; ``over[i]`` is set when more than ``cap`` survive, in which case the
    caller uses the direct float64 fallback. Survivor order does not matter: the caller's
    re-rank sorts by (distance, insertion order).
    """
    nq = queries.shape[0]
    for i in range(nq):
        total = 0
        for p in range(probes.shape[1]):
            lst = probes[i, p]
            total += offsets[lst + 1] - offsets[lst]
        cand_count[i] = total
        surv_count[i] = 0
        if total == 0:
            continue
        rows = np.empty(total, dtype=np.int64)
        dist = np.empty(total, dtype=np.float32)
        q = queries[i]
        j = 0
        for p in range(probes.shape[1]):
            lst = probes[i, p]
            for r in range(offsets[lst], offsets[lst + 1]):
                dot = _dot(q, base[r])
                if metric == L2:  # same operation order as distance.squared_l2
                    v = (np.float32(-2.0) * dot + q_sq[i]) + sq_norms[r]
                    dist[j] = v if v > 0 else np.float32(0.0)
                elif metric == IP:
                    dist[j] = -dot
                else:
                    dist[j] = np.float32(1.0) - dot
                rows[j] = r
                j += 1
        kk = min(k, total)
        kth = np.partition(dist, kk - 1)[kk - 1]
        threshold = np.float64(kth) + 2.0 * bound[i]
        s = 0
        for j in range(total):
            if np.float64(dist[j]) <= threshold:
                s += 1
        if s > cap:
            over[i] = True
            continue
        c = 0
        for j in range(total):
            if np.float64(dist[j]) <= threshold:
                surv_rows[i, c] = rows[j]
                c += 1
        surv_count[i] = c
