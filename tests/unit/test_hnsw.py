"""HNSWIndex: graph structure, determinism, incremental insertion, search correctness."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vectorforge import EmptyIndexError, FlatIndex, HNSWIndex, make_index
from vectorforge.reference import row_distances
from vectorforge.types import DimensionMismatchError, Metric


def _clustered(rng, n=1500, d=16, c=12):
    centres = rng.normal(scale=6.0, size=(c, d))
    return (centres[rng.integers(c, size=n)] + rng.normal(size=(n, d))).astype(np.float32)


def _data(rng, n, nq, d=16, c=12):
    """Base vectors and held-out queries drawn from the same blobs."""
    x = _clustered(np.random.default_rng(rng.integers(1 << 30)), n + nq, d, c)
    return x[:n], x[n:]


def _build(x, metric="l2", **kw):
    h = HNSWIndex(x.shape[1], metric, **kw)
    h.add(x)
    return h


def _recall(found, truth):
    return np.mean([np.intersect1d(f, t).size / t.size for f, t in zip(found, truth, strict=True)])


def _check_graph(h):
    """Structural invariants of a valid HNSW graph."""
    n = h.ntotal
    levels = h.levels()
    assert levels.min() >= 0 and h.max_level == levels.max()
    assert levels[h.entry_point] == h.max_level
    for v in range(n):
        for layer in range(levels[v] + 1):
            nb = h.neighbors(v, layer)
            assert nb.size <= (h.M0 if layer == 0 else h.M)
            assert np.all((nb >= 0) & (nb < n)), "neighbour id out of range"
            assert v not in nb, "self-loop"
            assert np.unique(nb).size == nb.size, "duplicate edge"
            assert np.all(levels[nb] >= layer), "link to a node absent from this layer"
        assert h.neighbors(v, levels[v] + 1).size == 0
    sizes = h.layer_sizes()
    assert sizes[0] == n - h.n_aliases and np.all(np.diff(sizes) <= 0)


# ---- structure ---------------------------------------------------------------------------


def test_graph_invariants_and_level_distribution(rng):
    h = _build(_clustered(rng, n=3000), M=8, ef_construction=40)
    _check_graph(h)
    above = (h.levels() >= 1).mean()
    assert abs(above - 1 / 8) < 0.03  # P(level >= 1) = 1/M
    st = h.stats()
    assert st["layer_sizes"][0] == 3000 and st["degree0_max"] <= 16
    assert sum(st["degree0_hist"]) == 3000
    assert st["layer0_reachable"] > 0.99


def test_hand_constructed_line_graph():
    """Points on a line: every node links to its true neighbours; search is exact."""
    x = np.stack([np.arange(40, dtype=np.float32), np.zeros(40, np.float32)], axis=1)
    h = _build(x, M=2, ef_construction=10)
    _check_graph(h)
    for v in range(1, 39):  # the heuristic keeps one link per side, the nearest ones
        nb = set(h.neighbors(v).tolist())
        assert nb & {v - 1} or nb & {v + 1}
    ids, d = h.search(np.array([17.2, 0.0]), 3, ef_search=40)
    np.testing.assert_array_equal(ids, [17, 18, 16])
    q = np.float64(np.float32(17.2))  # the query is stored as float32
    np.testing.assert_array_equal(d, np.float32((q - np.array([17, 18, 16])) ** 2))


def test_empty_and_single_vector_index():
    h = HNSWIndex(4)
    with pytest.raises(EmptyIndexError):
        h.search(np.zeros(4), 1)
    assert h.stats()["ntotal"] == 0 and h.entry_point == -1
    h.add(np.ones((1, 4)))
    ids, d = h.search(np.zeros(4), 3)
    np.testing.assert_array_equal(ids, [0, -1, -1])
    assert d[0] == 4.0 and np.isinf(d[1:]).all()
    assert h.max_level == h.levels()[0] and h.neighbors(0).size == 0


def test_seeded_reproducibility(rng):
    x = _clustered(rng, n=800)
    a, b, c = _build(x, seed=3), _build(x, seed=3), _build(x, seed=4)
    np.testing.assert_array_equal(a.levels(), b.levels())
    assert all(np.array_equal(a.neighbors(v), b.neighbors(v)) for v in range(800))
    assert not np.array_equal(a.levels(), c.levels())


def test_incremental_insertion_equals_bulk_build(rng):
    """Levels are drawn in insertion order, so batching does not change the graph."""
    x = _clustered(rng, n=900)
    bulk = _build(x, M=6, seed=1)
    inc = HNSWIndex(x.shape[1], M=6, seed=1)
    for s in (0, 1, 2, 50, 333, 600):
        inc.add(x[s : {0: 1, 1: 2, 2: 50, 50: 333, 333: 600, 600: 900}[s]])
    assert inc.ntotal == 900
    np.testing.assert_array_equal(bulk.levels(), inc.levels())
    for v in range(900):
        for layer in range(bulk.levels()[v] + 1):
            np.testing.assert_array_equal(bulk.neighbors(v, layer), inc.neighbors(v, layer))
    q = x[:50] + 0.1
    np.testing.assert_array_equal(bulk.batch_search(q, 10).ids, inc.batch_search(q, 10).ids)


def test_one_at_a_time_inserts_grow_capacity(rng):
    x = _clustered(rng, n=600, d=8)
    h = HNSWIndex(8, M=4, ef_construction=16)
    for v in x:
        h.add(v)
    _check_graph(h)
    assert h.store._data.shape[0] >= 600 and h._nbr0.shape[0] >= 600
    truth = FlatIndex(8)
    truth.add(x)
    q = x[::7] + 0.05
    assert _recall(h.batch_search(q, 5, ef_search=100).ids, truth.batch_search(q, 5).ids) > 0.95


def test_memory_accounting(rng):
    h = _build(_clustered(rng, n=1000), M=8)
    upper_rows = int(h.levels().astype(int).sum())
    assert h.graph_bytes() == 1000 * (16 * 4 + 21) + upper_rows * (8 * 4 + 4)
    assert h.memory_bytes() == h.store.nbytes() + h.graph_bytes()


# ---- search correctness ---------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
@pytest.mark.parametrize("k", [1, 10, 50])
def test_examining_every_vector_equals_flat(rng, metric, k):
    """With ef >= n every reachable node stays in the result list. When the re-rank counter
    shows that all n vectors were examined, the result must equal certified Flat exactly."""
    x, q = _data(rng, 400, 30)
    h, f = _build(x, metric), FlatIndex(x.shape[1], metric)
    f.add(x)
    res = h.batch_search(q, k, ef_search=400)
    assert res.stats["candidates"] == 30 * 400  # every vector examined for every query
    ref = f.batch_search(q, k)
    np.testing.assert_array_equal(res.ids, ref.ids)
    np.testing.assert_array_equal(res.distances, ref.distances)


def test_ties_and_duplicates_follow_flat_order(rng):
    """Integer data with many exact ties and duplicate vectors: lowest row wins, as in Flat."""
    base = rng.integers(0, 3, size=(300, 6)).astype(np.float32)
    base = np.vstack([base, base[:100]])  # 100 exact duplicates
    q = base[rng.choice(400, 25)] + rng.integers(0, 2, size=(25, 6))
    h, f = _build(base, M=8), FlatIndex(6)
    f.add(base)
    res = h.batch_search(q, 20, ef_search=400)
    assert h.n_aliases == 400 - np.unique(base, axis=0).shape[0]  # every repeat is an alias
    if res.stats["candidates"] == 25 * 400:  # all examined (expected at this size)
        np.testing.assert_array_equal(res.ids, f.batch_search(q, 20).ids)
    for row in res.ids:
        assert np.unique(row[row >= 0]).size == (row >= 0).sum()


@pytest.mark.parametrize("metric", ["l2", "ip", "cosine"])
def test_many_duplicates_stay_findable(rng, metric):
    """50 copies each of 40 points. Without aliasing, the diversity heuristic left whole groups
    of copies without incoming links (19% unreachable). Every copy must now be returned."""
    pts = rng.normal(size=(40, 8)).astype(np.float32)
    x = np.repeat(pts, 50, axis=0)
    h = _build(x, metric, M=8, ef_construction=64)
    _check_graph(h)
    st = h.stats()
    assert h.n_aliases == 40 * 49 and st["layer0_reachable"] == 1.0
    np.testing.assert_array_equal(h.aliases()[1:50], 0)  # first copy is the graph node
    res = h.batch_search(pts[:10], 50, ef_search=40)
    assert res.stats["candidates"] == 10 * 2000  # all 40 nodes and their aliases examined
    f = FlatIndex(8, metric)
    f.add(x)
    np.testing.assert_array_equal(res.ids, f.batch_search(pts[:10], 50).ids)  # incl. tie order
    if metric != "ip":  # nearest is the point itself: all 50 copies, in row order
        np.testing.assert_array_equal(res.ids, np.arange(500).reshape(10, 50))


def test_aliases_with_custom_ids_and_later_inserts(rng):
    x = _clustered(rng, n=300)
    h = HNSWIndex(x.shape[1], M=8)
    h.add(x, np.arange(300) + 1000)
    h.add(x[[5, 5, 7]], [1, 2, 3])  # duplicates arriving later, two of the same vector
    assert h.n_aliases == 3
    ids, d = h.search(x[5], 3)
    np.testing.assert_array_equal(ids, [1005, 1, 2])
    assert d[0] == d[1] == d[2] == 0


def test_results_valid_sorted_and_accurate(rng):
    x, q = _data(rng, 1200, 40)
    h = _build(x, M=8, ef_construction=50)
    res = h.batch_search(q, 15, ef_search=20)
    assert res.ids.shape == (40, 15) and np.all(res.ids >= 0)
    assert np.all(np.diff(res.distances, axis=1) >= 0)
    exact = row_distances(x, q, res.ids, Metric.L2).astype(np.float32)
    np.testing.assert_array_equal(res.distances, exact)  # float64 re-rank, not float32 traversal
    c = res.counters
    assert res.ndis == c["descent"] + c["layer0"] + c["rerank"] and c["rerank"] == 40 * 20
    assert res.stats["hops"] > 0


def test_single_and_batch_queries_agree(rng):
    x, q = _data(rng, 1000, 20)
    h = _build(x, M=8)
    batch = h.batch_search(q, 10, ef_search=32)
    for i in range(20):
        ids, d = h.search(q[i], 10, ef_search=32)
        np.testing.assert_array_equal(ids, batch.ids[i])
        np.testing.assert_array_equal(d, batch.distances[i])


def test_recall_against_flat_improves_with_ef(rng):
    x, q = _data(rng, 4000, 100, d=24)
    h, f = _build(x, M=12, ef_construction=100), FlatIndex(24)
    f.add(x)
    truth = f.batch_search(q, 10).ids
    low = _recall(h.batch_search(q, 10, ef_search=10).ids, truth)
    high = _recall(h.batch_search(q, 10, ef_search=200).ids, truth)
    assert high >= low and high >= 0.99


def test_custom_ids_are_returned(rng):
    x = _clustered(rng, n=500)
    h = HNSWIndex(x.shape[1], M=8)
    ids = np.arange(500) * 3 + 7
    h.add(x[:200], ids[:200])
    h.add(x[200:], ids[200:])
    found, _ = h.search(x[321], 1, ef_search=50)
    assert found[0] == ids[321]


def test_k_larger_than_index_pads(rng):
    h = _build(_clustered(rng, n=12), M=4)
    ids, d = h.search(np.zeros(16), 20, ef_search=5)
    assert (ids >= 0).sum() == 12 and np.all(ids[12:] == -1) and np.isinf(d[12:]).all()


def test_large_offset_vectors_are_ranked_accurately(rng):
    """1e4 offset with unit-scale differences: direct-difference float32 traversal still works."""
    x, q = _data(rng, 1000, 30)
    x, q = (1e4 + x).astype(np.float32), (1e4 + q).astype(np.float32)
    h, f = _build(x, M=8), FlatIndex(x.shape[1])
    f.add(x)
    res = h.batch_search(q, 10, ef_search=100)
    assert _recall(res.ids, f.batch_search(q, 10).ids) > 0.97
    np.testing.assert_array_equal(
        res.distances, row_distances(x, q, res.ids, Metric.L2).astype(np.float32)
    )


def test_cosine_is_scale_invariant_and_rejects_zero(rng):
    x, q = _data(rng, 600, 10)
    h = _build(x, "cosine", M=8)
    a = h.batch_search(q, 5).ids
    np.testing.assert_array_equal(a, h.batch_search(q * 37.5, 5).ids)
    with pytest.raises(ValueError):
        h.add(np.zeros((1, x.shape[1])))


def test_concurrent_searches_match_sequential(rng):
    x, q = _data(rng, 1500, 64)
    h = _build(x, M=8)
    expected = [h.batch_search(q[i : i + 8], 10).ids for i in range(0, 64, 8)]
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda i: h.batch_search(q[i : i + 8], 10).ids, range(0, 64, 8)))
    for e, g in zip(expected, got, strict=True):
        np.testing.assert_array_equal(e, g)


def test_visited_epoch_wraparound(rng):
    x, q = _data(rng, 500, 10)
    h = _build(x, M=8)
    expected = h.batch_search(q, 10).ids
    h._epoch = 2**32 - 4  # the next searches cross the uint32 limit
    np.testing.assert_array_equal(h.batch_search(q, 10).ids, expected)
    assert h._epoch < 100


# ---- validation ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw",
    [{"M": 1}, {"M": 0}, {"M": 2.5}, {"M": True}, {"ef_construction": 0}, {"ef_search": 0},
     {"ef_search": "8"}],
)
def test_invalid_parameters(kw):
    with pytest.raises(ValueError):
        HNSWIndex(8, **kw)


def test_invalid_search_and_insert_inputs(rng):
    h = _build(_clustered(rng, n=50, d=8), M=4)
    with pytest.raises(ValueError):
        h.search(np.zeros(8), 3, ef_search=0)
    with pytest.raises(TypeError):
        h.search(np.zeros(8), 3, nprobe=4)
    with pytest.raises(DimensionMismatchError):
        h.add(np.zeros((2, 9)))
    with pytest.raises(ValueError):
        h.add(np.full((1, 8), np.nan))
    with pytest.raises(ValueError):
        h.search(np.zeros(8), 0)


def test_factory_and_ef_below_m():
    h = make_index("hnsw", 8, "l2", M=8, ef_construction=2)  # raised to M internally
    h.add(np.random.default_rng(0).normal(size=(100, 8)))
    _check_graph(h)
    assert isinstance(h, HNSWIndex) and h.stats()["kind"] == "hnsw"
