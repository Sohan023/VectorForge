"""Numba kernels for HNSW construction and search (imported lazily by :mod:`vectorforge.hnsw`).

Graph layout (all arrays owned by :class:`vectorforge.hnsw.HNSWIndex`; a node id is a store row):

* layer 0: ``nbr0[node, :deg0[node]]``, at most ``M0 = 2*M`` neighbours per node;
* layers >= 1: only nodes whose level is >= 1 have them. Node ``v`` at level ``L`` owns the
  ``L`` consecutive rows ``up_off[v] .. up_off[v] + L - 1`` of ``up_nbr`` / ``up_deg`` (one row
  per layer, at most ``M`` neighbours each), so upper layers cost nothing for the ~94% of nodes
  that live only on layer 0.

Graph traversal uses float32 distances (direct differences for L2, so no cancellation far from
the origin). The final candidates of a query are re-ranked with float64 distances computed
directly, then ordered by (distance, row): the same distance definitions and tie rule as
:mod:`vectorforge.reference` and :class:`vectorforge.flat.FlatIndex`. This makes the returned
distances and ordering accurate for the vectors HNSW found; it does not make HNSW exact,
because a true neighbour that the graph search never reached cannot be returned.

Exact duplicates: a diversity-pruned graph cannot give every copy of a repeated vector an
incoming link (each neighbour list keeps at most one of them, since the others add no new
direction), so copies would become unreachable. A new vector identical to a node found by its
own layer-0 insertion search is therefore stored as an *alias* of that node instead of a graph
node: ``alias_of[row]`` names the node and ``alias_next`` chains a node's aliases. Searches expand
aliases at the re-rank, where they share their node's distance and are ordered by row.

Visited nodes are marked with a per-search epoch number in a reusable ``uint32`` array, so no
array is cleared between searches. Callers serialise access to that array (see the index lock).
"""

from __future__ import annotations

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic

L2, IP, COSINE = 0, 1, 2
_EPOCH_LIMIT = 4294967295  # uint32 max: the visited array is cleared before an epoch reaches it


# The float32 loops are separate leaf functions so LLVM vectorises them (AVX2: 8 floats per
# instruction); ``_dist32`` only dispatches and is inlined into its callers at Numba IR level.
# Measured on 128-d rows in cache: 12-14 ns per distance, against 35 ns when the metric branch
# and the loops shared one function called through another (the call was not inlined, which
# also prevented vectorisation).
@njit(cache=True, fastmath={"reassoc", "contract"})
def _l2_32(a, b):  # pragma: no cover - compiled
    acc = np.float32(0.0)
    for t in range(a.shape[0]):
        diff = a[t] - b[t]
        acc += diff * diff
    return acc


@njit(cache=True, fastmath={"reassoc", "contract"})
def _dot32(a, b):  # pragma: no cover - compiled
    acc = np.float32(0.0)
    for t in range(a.shape[0]):
        acc += a[t] * b[t]
    return acc


@njit(cache=True, inline="always")
def _dist32(a, b, metric):  # pragma: no cover - compiled
    if metric == L2:
        return _l2_32(a, b)
    if metric == IP:
        return -_dot32(a, b)
    return np.float32(1.0) - _dot32(a, b)


@njit(cache=True)
def _dist64(a, b, metric):  # pragma: no cover - compiled
    """Direct float64 distance, the same definitions as ``distance.exact_distances``."""
    acc = 0.0
    if metric == L2:
        for t in range(a.shape[0]):
            diff = np.float64(a[t]) - np.float64(b[t])
            acc += diff * diff
        return acc
    if metric == IP:
        for t in range(a.shape[0]):
            acc += np.float64(a[t]) * np.float64(b[t])
        return -acc
    na = 0.0
    nb = 0.0
    for t in range(a.shape[0]):
        na += np.float64(a[t]) * np.float64(a[t])
        nb += np.float64(b[t]) * np.float64(b[t])
    na = np.sqrt(na)
    nb = np.sqrt(nb)
    for t in range(a.shape[0]):  # 1 - cos = ||a/|a| - b/|b|||^2 / 2, no cancellation near 0
        diff = np.float64(a[t]) / na - np.float64(b[t]) / nb
        acc += diff * diff
    return 0.5 * acc


@njit(cache=True, inline="always")
def _links(node, layer, nbr0, deg0, up_off, up_nbr, up_deg):  # pragma: no cover - compiled
    if layer == 0:
        return nbr0[node], deg0[node]
    s = up_off[node] + layer - 1
    return up_nbr[s], up_deg[s]


@njit(cache=True, inline="always")
def _set_degree(node, layer, value, deg0, up_off, up_deg):  # pragma: no cover - compiled
    if layer == 0:
        deg0[node] = value
    else:
        up_deg[up_off[node] + layer - 1] = value


@njit(cache=True, inline="always")
def _next_epoch(visited, epoch):  # pragma: no cover - compiled
    epoch += 1
    if epoch >= _EPOCH_LIMIT:
        visited[:] = 0
        epoch = 1
    return epoch


@njit(cache=True)
def _grow(a):  # pragma: no cover - compiled
    b = np.empty(2 * a.size, a.dtype)
    b[: a.size] = a
    return b


@intrinsic
def _prefetch(typingctx, arr, row, col):  # pragma: no cover - compiled
    """Emit ``llvm.prefetch`` for ``arr[row, col]`` (read, keep in all cache levels)."""
    sig = types.void(arr, row, col)

    def codegen(context, builder, signature, args):
        aryty = signature.args[0]
        ary = context.make_array(aryty)(context, builder, args[0])
        r = context.cast(builder, args[1], signature.args[1], types.intp)
        c = context.cast(builder, args[2], signature.args[2], types.intp)
        ptr = cgutils.get_item_pointer(context, builder, aryty, ary, [r, c], wraparound=False)
        i8p = builder.bitcast(ptr, ir.IntType(8).as_pointer())
        i32 = ir.IntType(32)
        fnty = ir.FunctionType(ir.VoidType(), [ir.IntType(8).as_pointer(), i32, i32, i32])
        fn = cgutils.get_or_insert_function(builder.module, fnty, "llvm.prefetch.p0i8")
        builder.call(fn, [i8p, i32(0), i32(3), i32(1)])
        return context.get_dummy_value()

    return sig, codegen


# ---- binary heaps on (distance, node) pairs ------------------------------------------------


@njit(cache=True, inline="always")
def _min_push(hd, hn, size, d, n):  # pragma: no cover - compiled
    i = size
    while i > 0:
        p = (i - 1) >> 1
        if hd[p] <= d:
            break
        hd[i] = hd[p]
        hn[i] = hn[p]
        i = p
    hd[i] = d
    hn[i] = n
    return size + 1


@njit(cache=True, inline="always")
def _min_pop(hd, hn, size):  # pragma: no cover - compiled
    """Remove the root (smallest distance); the caller reads it first."""
    size -= 1
    d = hd[size]
    n = hn[size]
    i = 0
    while True:
        c = 2 * i + 1
        if c >= size:
            break
        if c + 1 < size and hd[c + 1] < hd[c]:
            c += 1
        if hd[c] >= d:
            break
        hd[i] = hd[c]
        hn[i] = hn[c]
        i = c
    if size > 0:
        hd[i] = d
        hn[i] = n
    return size


@njit(cache=True, inline="always")
def _max_push(hd, hn, size, d, n):  # pragma: no cover - compiled
    i = size
    while i > 0:
        p = (i - 1) >> 1
        if hd[p] >= d:
            break
        hd[i] = hd[p]
        hn[i] = hn[p]
        i = p
    hd[i] = d
    hn[i] = n
    return size + 1


@njit(cache=True, inline="always")
def _max_pop(hd, hn, size):  # pragma: no cover - compiled
    """Remove the root (largest distance)."""
    size -= 1
    d = hd[size]
    n = hn[size]
    i = 0
    while True:
        c = 2 * i + 1
        if c >= size:
            break
        if c + 1 < size and hd[c + 1] > hd[c]:
            c += 1
        if hd[c] <= d:
            break
        hd[i] = hd[c]
        hn[i] = hn[c]
        i = c
    if size > 0:
        hd[i] = d
        hn[i] = n
    return size


# ---- search primitives -----------------------------------------------------------------------


@njit(cache=True)
def _greedy(q, ep, ep_d, layer, base, metric, nbr0, deg0, up_off, up_nbr, up_deg, nd):
    # pragma: no cover - compiled
    """Greedy descent on one upper layer: move to a closer neighbour until none is closer."""
    changed = True
    while changed:
        changed = False
        lk, deg = _links(ep, layer, nbr0, deg0, up_off, up_nbr, up_deg)
        best = ep
        for j in range(deg):
            e = lk[j]
            d = _dist32(q, base[e], metric)
            nd += 1
            if d < ep_d:
                ep_d = d
                best = e
                changed = True
        ep = best
    return ep, ep_d, nd


@njit(cache=True)
def _search_layer(
    q, ep, ep_d, ef, layer, base, metric, nbr0, deg0, up_off, up_nbr, up_deg,
    visited, epoch, cd, cn, rd, rn, nd,
):  # pragma: no cover - compiled
    """Best-first search of one layer (Malkov & Yashunin, Algorithm 2) from entry ``ep``.

    ``cd/cn`` is the candidate min-heap (grown if needed, hence returned), ``rd/rn`` the result
    max-heap of capacity ``ef + 1``. Stops when the closest unexpanded candidate is farther than
    the farthest of the ``ef`` results. Returns (result count, cd, cn, distances, expansions);
    the results are ``rd/rn[:count]`` in heap order.
    """
    visited[ep] = epoch
    csize = _min_push(cd, cn, 0, ep_d, ep)
    rsize = _max_push(rd, rn, 0, ep_d, ep)
    hops = 0
    while csize > 0:
        dc = cd[0]
        c = cn[0]
        if dc > rd[0]:
            break
        csize = _min_pop(cd, cn, csize)
        hops += 1
        lk, deg = _links(c, layer, nbr0, deg0, up_off, up_nbr, up_deg)
        for j in range(deg):  # start loading every unvisited neighbour before computing any
            e = lk[j]
            if visited[e] != epoch:
                for t in range(0, base.shape[1], 16):  # 16 floats = one 64-byte cache line
                    _prefetch(base, e, t)
        for j in range(deg):
            e = lk[j]
            if visited[e] == epoch:
                continue
            visited[e] = epoch
            de = _dist32(q, base[e], metric)
            nd += 1
            if rsize < ef or de < rd[0]:
                if csize == cd.size:
                    cd = _grow(cd)
                    cn = _grow(cn)
                csize = _min_push(cd, cn, csize, de, e)
                rsize = _max_push(rd, rn, rsize, de, e)
                if rsize > ef:
                    rsize = _max_pop(rd, rn, rsize)
    return rsize, cd, cn, nd, hops


@njit(cache=True)
def _select_neighbors(cand_n, cand_d, count, m, base, metric, out, nd):
    # pragma: no cover - compiled
    """Diversity heuristic (Malkov & Yashunin, Algorithm 4, no candidate extension).

    Candidates come sorted by distance to the new element. A candidate is kept only if it is
    closer to the new element than to every neighbour already kept, so the kept links point in
    different directions. With fewer than ``m`` candidates all are kept (as hnswlib does).
    Returns (number kept, distance count).
    """
    if count < m:
        for i in range(count):
            out[i] = cand_n[i]
        return count, nd
    kept = 0
    for i in range(count):
        e = cand_n[i]
        de = cand_d[i]
        good = True
        for j in range(kept):
            nd += 1
            if _dist32(base[e], base[out[j]], metric) < de:
                good = False
                break
        if good:
            out[kept] = e
            kept += 1
            if kept >= m:
                break
    return kept, nd


@njit(cache=True)
def _connect(e, node, layer, mmax, base, metric, nbr0, deg0, up_off, up_nbr, up_deg,
             pd, pn, out, nd):  # pragma: no cover - compiled
    """Add the link ``e -> node``; if ``e`` is full, re-select its links with the heuristic.

    Pruning can drop ``node`` or older links, so edges are not always reciprocal (as in HNSW).
    """
    lk, deg = _links(e, layer, nbr0, deg0, up_off, up_nbr, up_deg)
    if deg < mmax:
        lk[deg] = node
        _set_degree(e, layer, deg + 1, deg0, up_off, up_deg)
        return nd
    x = base[e]
    for j in range(deg):
        pn[j] = lk[j]
        pd[j] = _dist32(x, base[lk[j]], metric)
    pn[deg] = node
    pd[deg] = _dist32(x, base[node], metric)
    nd += deg + 1
    order = np.argsort(pd[: deg + 1])
    kept, nd = _select_neighbors(pn[order], pd[order], deg + 1, mmax, base, metric, out, nd)
    for j in range(kept):
        lk[j] = out[j]
    _set_degree(e, layer, kept, deg0, up_off, up_deg)
    return nd


# ---- entry points ------------------------------------------------------------------------------


@njit(cache=True)
def _identical(a, b):  # pragma: no cover - compiled
    for t in range(a.shape[0]):
        if a[t] != b[t]:
            return False
    return True


@njit(cache=True)
def insert_nodes(
    start, end, base, metric, levels, nbr0, deg0, up_off, up_nbr, up_deg, alias_of, alias_next,
    m, m0, ef_construction, state, visited, epoch, counters,
):  # pragma: no cover - compiled
    """Insert rows ``start..end-1`` of ``base`` one at a time (Malkov & Yashunin, Algorithm 1).

    The searches of all layers run first and the links are made afterwards. That is equivalent
    to the paper's order (a layer's links do not affect searches on other layers) and lets a
    vector identical to a found node become its alias before any link is made.
    ``state = [entry row, top level]`` (entry -1 for an empty graph) is updated in place.
    ``counters`` accumulates [distance computations, aliases]. Returns the last visited epoch.
    """
    cd = np.empty(1024, np.float32)
    cn = np.empty(1024, np.int32)
    rd = np.empty(ef_construction + 1, np.float32)
    rn = np.empty(ef_construction + 1, np.int32)
    res_d = np.empty((31, ef_construction + 1), np.float32)  # per-layer results
    res_n = np.empty((31, ef_construction + 1), np.int32)
    res_c = np.zeros(31, np.int64)
    sel = np.empty(m0 + 1, np.int32)
    out = np.empty(m0 + 1, np.int32)
    pd = np.empty(m0 + 1, np.float32)
    pn = np.empty(m0 + 1, np.int32)
    nd = 0
    for node in range(start, end):
        lvl = np.int64(levels[node])
        deg0[node] = 0
        for layer in range(lvl):
            up_deg[up_off[node] + layer] = 0
        if state[0] < 0:  # first node: it becomes the entry point
            state[0] = node
            state[1] = lvl
            continue
        q = base[node]
        ep = np.int64(state[0])
        top = state[1]
        ep_d = _dist32(q, base[ep], metric)
        nd += 1
        for layer in range(top, lvl, -1):  # layers above the node's level: greedy descent
            ep, ep_d, nd = _greedy(q, ep, ep_d, layer, base, metric, nbr0, deg0, up_off, up_nbr,
                                   up_deg, nd)
        low = min(top, lvl)
        for layer in range(low, -1, -1):
            epoch = _next_epoch(visited, epoch)
            rsize, cd, cn, nd, _ = _search_layer(
                q, ep, ep_d, ef_construction, layer, base, metric, nbr0, deg0, up_off, up_nbr,
                up_deg, visited, epoch, cd, cn, rd, rn, nd,
            )
            order = np.argsort(rd[:rsize])
            for j in range(rsize):
                res_d[layer, j] = rd[order[j]]
                res_n[layer, j] = rn[order[j]]
            res_c[layer] = rsize
            ep = np.int64(res_n[layer, 0])  # closest element found: entry for the next layer
            ep_d = res_d[layer, 0]
        # An identical vector has exactly this float32 distance (same inputs, same arithmetic).
        d_self = _dist32(q, q, metric)
        canon = -1
        for j in range(res_c[0]):
            if res_d[0, j] == d_self and _identical(base[res_n[0, j]], q):
                canon = res_n[0, j]
                break
        if canon >= 0:  # exact duplicate: alias of an existing node, no links, no entry update
            alias_of[node] = canon
            alias_next[node] = alias_next[canon]
            alias_next[canon] = node
            levels[node] = 0
            counters[1] += 1
            continue
        for layer in range(low, -1, -1):
            kept, nd = _select_neighbors(res_n[layer], res_d[layer], res_c[layer], m, base,
                                         metric, sel, nd)
            lk, _ = _links(node, layer, nbr0, deg0, up_off, up_nbr, up_deg)
            for j in range(kept):
                lk[j] = sel[j]
            _set_degree(node, layer, kept, deg0, up_off, up_deg)
            mmax = m0 if layer == 0 else m
            for j in range(kept):
                nd = _connect(sel[j], node, layer, mmax, base, metric, nbr0, deg0, up_off,
                              up_nbr, up_deg, pd, pn, out, nd)
        if lvl > top:
            state[0] = node
            state[1] = lvl
    counters[0] += nd
    return epoch


@njit(cache=True)
def search_batch(
    queries, base, row_ids, metric, nbr0, deg0, up_off, up_nbr, up_deg, alias_next, entry, top,
    ef, k, visited, epoch, out_ids, out_d, counters,
):  # pragma: no cover - compiled
    """k-NN search for every query (Malkov & Yashunin, Algorithm 5) with a float64 re-rank.

    Writes the external ids ``row_ids[row]`` and float64 distances (stored as float32) of the
    best ``k`` candidates, ordered by (distance, row), padding with -1 / inf. ``counters`` sums
    [descent distances, layer-0 distances, re-ranked nodes, layer-0 expansions, candidates
    including aliases] over the batch. Doing the id mapping and padding here instead of in
    NumPy saves ~25 us per call (measured). Returns the last visited epoch.
    """
    cd = np.empty(1024, np.float32)
    cn = np.empty(1024, np.int32)
    rd = np.empty(ef + 1, np.float32)
    rn = np.empty(ef + 1, np.int32)
    for i in range(queries.shape[0]):
        q = queries[i]
        ep = np.int64(entry)
        ep_d = _dist32(q, base[ep], metric)
        nd = 1
        for layer in range(top, 0, -1):
            ep, ep_d, nd = _greedy(q, ep, ep_d, layer, base, metric, nbr0, deg0, up_off, up_nbr,
                                   up_deg, nd)
        epoch = _next_epoch(visited, epoch)
        rsize, cd, cn, nd0, hops = _search_layer(
            q, ep, ep_d, ef, 0, base, metric, nbr0, deg0, up_off, up_nbr, up_deg,
            visited, epoch, cd, cn, rd, rn, 0,
        )
        total = rsize
        for j in range(rsize):  # aliases share their node's vector, hence its distance
            a = alias_next[rn[j]]
            while a >= 0:
                total += 1
                a = alias_next[a]
        rows = np.empty(total, np.int64)
        d64 = np.empty(total, np.float64)
        t = 0
        for j in range(rsize):
            dj = _dist64(q, base[rn[j]], metric)
            rows[t] = rn[j]
            d64[t] = dj
            t += 1
            a = alias_next[rn[j]]
            while a >= 0:
                rows[t] = a
                d64[t] = dj
                t += 1
                a = alias_next[a]
        by_row = np.argsort(rows)  # row order first, so the stable sort breaks ties by row
        rows = rows[by_row]
        d64 = d64[by_row]
        order = np.argsort(d64, kind="mergesort")
        kk = min(k, total)
        for j in range(kk):
            out_ids[i, j] = row_ids[rows[order[j]]]
            out_d[i, j] = d64[order[j]]
        for j in range(kk, k):
            out_ids[i, j] = -1
            out_d[i, j] = np.inf
        counters[0] += nd
        counters[1] += nd0
        counters[2] += rsize
        counters[3] += hops
        counters[4] += total
    return epoch
