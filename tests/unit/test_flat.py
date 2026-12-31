"""FlatIndex must equal an exhaustive float64 search, including on adversarial data."""

import numpy as np
import pytest

from vectorforge import EmptyIndexError, FlatIndex, Metric, make_index
from vectorforge.reference import exhaustive_search
from vectorforge.types import DimensionMismatchError


def oracle(base, queries, metric, k):
    """Independent per-query float64 loops: no norm expansion, no shared top-k code."""
    b, q = base.astype(np.float64), queries.astype(np.float64)
    d = np.empty((len(q), len(b)))
    for i, qi in enumerate(q):
        if metric is Metric.L2:
            d[i] = ((b - qi) ** 2).sum(axis=1)
        elif metric is Metric.IP:
            d[i] = -(b @ qi)
        else:
            d[i] = 1 - (b @ qi) / (np.linalg.norm(b, axis=1) * np.linalg.norm(qi))
    order = np.argsort(d, axis=1, kind="stable")[:, :k]  # stable: ties -> lowest row
    return order, np.take_along_axis(d, order, axis=1)


def assert_exact(idx, queries, k):
    """Compare with the direct float64 reference on the vectors the index actually stores."""
    res = idx.batch_search(queries, k)
    kk = min(k, idx.ntotal)
    stored_queries = idx._prepare(queries, "q")
    ref_rows, ref_d = exhaustive_search(idx.store.vectors, stored_queries, kk, idx.metric)
    np.testing.assert_array_equal(res.ids[:, :kk], idx.store.ids[ref_rows])
    np.testing.assert_array_equal(res.distances[:, :kk], ref_d.astype(np.float32))
    return res


def build(base, metric=Metric.L2, **kw):
    idx = FlatIndex(base.shape[1], metric, **kw)
    idx.add(base)
    return idx


# ---- agreement with an independent implementation ------------------------------------------


@pytest.mark.parametrize("metric", list(Metric))
def test_matches_independent_oracle(rng, metric):
    base = rng.normal(size=(500, 32)).astype(np.float32)
    queries = rng.normal(size=(20, 32)).astype(np.float32)
    res = build(base, metric).batch_search(queries, 10)
    ref_ids, ref_d = oracle(base, queries, metric, 10)
    np.testing.assert_array_equal(res.ids, ref_ids)
    np.testing.assert_allclose(res.distances, ref_d, rtol=1e-6, atol=1e-6)


def test_negative_inner_products_rank_largest_dot_first():
    base = np.array([[1, 0], [-3, 0], [2, 0]], dtype=np.float32)
    ids, d = build(base, Metric.IP).search(np.array([-1, 0], dtype=np.float32), 3)
    assert ids.tolist() == [1, 0, 2] and d.tolist() == [-3.0, 1.0, 2.0]


# ---- adversarial numerics ------------------------------------------------------------------


@pytest.mark.parametrize("metric", list(Metric))
@pytest.mark.parametrize("offset", [1e3, 1e4, 1e6])
@pytest.mark.parametrize("max_candidates", [None, 10**9])  # with and without the fallback
def test_large_closely_spaced_vectors(rng, metric, offset, max_candidates):
    # ||x||^2 up to ~1e13 while neighbours are ~5 apart: float32 screening cannot separate
    # them, so the bound must keep every true neighbour (old fixed-pool code: recall 0.005).
    x = (offset + rng.normal(size=(3010, 24))).astype(np.float32)
    assert_exact(build(x[:3000], metric, max_candidates=max_candidates), x[3000:], 10)


def test_near_identical_vectors(rng):
    v = (1000 + rng.normal(size=16)).astype(np.float32)
    base = (v + rng.normal(scale=1e-3, size=(2000, 16))).astype(np.float32)
    assert_exact(build(base), np.stack([v, base[7], base[1999]]), 25)


def test_cancellation_case_from_audit(rng):
    # Clustered data with ||x||^2 ~ 1e4: float32 expansion error (~1e-2) exceeds many gaps.
    centres = rng.normal(0, 10, size=(8, 64))
    x = (centres[rng.integers(0, 8, 20_200)] + rng.normal(size=(20_200, 64))).astype(np.float32)
    assert_exact(build(x[:20_000]), x[20_000:], 10)


@pytest.mark.parametrize("scale", [1e-20, 1e-12, 1e15])
def test_tiny_and_huge_magnitudes(rng, scale):
    x = (scale * rng.normal(size=(1010, 8))).astype(np.float32)
    assert_exact(build(x[:1000]), x[1000:], 5)


def test_rejects_magnitudes_that_could_overflow(rng):
    idx = FlatIndex(4)
    with pytest.raises(ValueError, match="too large"):
        idx.add(np.full((1, 4), 1e19, dtype=np.float32))
    idx.add(rng.normal(size=(3, 4)))
    with pytest.raises(ValueError, match="too large"):
        idx.search(np.full(4, 1e19, dtype=np.float32), 1)


# ---- ties and duplicates -------------------------------------------------------------------


def test_ties_break_by_lowest_row(rng):
    base = rng.integers(0, 8, size=(2000, 6)).astype(np.float32)  # many equal distances
    queries = rng.integers(0, 8, size=(50, 6)).astype(np.float32)
    res = build(base).batch_search(queries, 10)
    ref_ids, ref_d = oracle(base, queries, Metric.L2, 10)
    assert any(len(set(r)) < len(r) for r in ref_d)  # the data really has ties
    np.testing.assert_array_equal(res.ids, ref_ids)
    np.testing.assert_array_equal(res.distances, ref_d)


def test_tie_groups_larger_than_the_candidate_pool(rng):
    # Dozens of vectors share the k-th distance: the pool certificate fails and the full row
    # is scanned, so the lowest tied rows are still returned.
    base = rng.integers(0, 3, size=(400, 4)).astype(np.float32)
    queries = rng.integers(0, 3, size=(30, 4)).astype(np.float32)
    res = build(base).batch_search(queries, 10)
    np.testing.assert_array_equal(res.ids, oracle(base, queries, Metric.L2, 10)[0])


def test_duplicate_vectors_all_returned_in_row_order(rng):
    v = rng.normal(size=(1, 4)).astype(np.float32)
    ids, d = build(np.repeat(v, 3, axis=0)).search(v[0], 3)
    assert ids.tolist() == [0, 1, 2] and np.all(d == 0)


# ---- k, batching, chunking and the fallback ------------------------------------------------


def test_k_equal_to_one_and_to_n(rng):
    base = rng.normal(size=(300, 8)).astype(np.float32)
    queries = rng.normal(size=(7, 8)).astype(np.float32)
    idx = build(base)
    for k in (1, 300):
        assert_exact(idx, queries, k)


def test_k_larger_than_n_is_padded(rng):
    idx = build(rng.normal(size=(3, 4)).astype(np.float32))
    ids, d = idx.search(rng.normal(size=4).astype(np.float32), 5)
    assert sorted(ids[:3].tolist()) == [0, 1, 2]
    assert ids[3:].tolist() == [-1, -1] and np.isinf(d[3:]).all()


def test_batch_equals_single_query(rng):
    centres = rng.normal(0, 10, size=(8, 64))
    x = (centres[rng.integers(0, 8, 20_100)] + rng.normal(size=(20_100, 64))).astype(np.float32)
    idx = build(x[:20_000])
    batch = idx.batch_search(x[20_000:], 10)
    for i, q in enumerate(x[20_000:]):
        ids, d = idx.search(q, 10)
        np.testing.assert_array_equal(ids, batch.ids[i])
        np.testing.assert_array_equal(d, batch.distances[i])


def test_many_chunks_equal_one_chunk(rng):
    base = rng.normal(size=(5000, 16)).astype(np.float32)
    queries = rng.normal(size=(97, 16)).astype(np.float32)
    one = build(base).batch_search(queries, 10)
    many_idx = build(base, max_chunk_bytes=200_000)  # ~3 queries per chunk
    many = assert_exact(many_idx, queries, 10)
    np.testing.assert_array_equal(one.ids, many.ids)


def test_fallback_path_is_exact(rng):
    # Huge common offset: the bound cannot separate anything, every query has ~1000 survivors,
    # more than max_candidates, so each one takes the direct float64 fallback.
    x = (1e6 + rng.normal(size=(1012, 8))).astype(np.float32)
    res = assert_exact(build(x[:1000], max_candidates=50), x[1000:], 5)
    assert res.ndis == 12 * 1000 + 12 * 1000  # screening pass + full fallback scan


def test_distance_count_semantics(rng):
    base = rng.normal(size=(500, 32)).astype(np.float32)
    res = build(base).batch_search(rng.normal(size=(20, 32)).astype(np.float32), 10)
    assert res.ndis == 20 * (500 + 10 + 16)  # screening + re-rank of the 26-vector pool
    assert res.counters == {"screen": 20 * 500, "rerank": 20 * 26, "fallback": 0}


def test_working_memory_stays_within_budget(rng):
    import tracemalloc

    idx = build(rng.normal(size=(50_000, 32)).astype(np.float32), max_chunk_bytes=8 * 2**20)
    queries = rng.normal(size=(400, 32)).astype(np.float32)
    tracemalloc.start()
    idx.batch_search(queries, 10)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    results = 400 * 10 * (8 + 4)
    assert peak <= 1.5 * 8 * 2**20 + results, f"peak {peak / 2**20:.1f} MiB vs budget 8 MiB"


# ---- API behaviour -------------------------------------------------------------------------


def test_returns_external_ids(rng):
    base = rng.normal(size=(5, 4)).astype(np.float32)
    idx = FlatIndex(4)
    idx.add(base, ids=np.array([50, 40, 30, 20, 10]))
    ids, d = idx.search(base[3], 1)
    assert ids[0] == 20 and d[0] == 0


def test_incremental_add_equals_bulk(rng):
    base = rng.normal(size=(200, 8)).astype(np.float32)
    q = rng.normal(size=(10, 8)).astype(np.float32)
    inc = FlatIndex(8)
    for part in np.array_split(base, 7):
        inc.add(part)
    np.testing.assert_array_equal(build(base).batch_search(q, 5).ids, inc.batch_search(q, 5).ids)


def test_errors(rng):
    idx = FlatIndex(4)
    with pytest.raises(EmptyIndexError):
        idx.search(np.zeros(4, dtype=np.float32), 1)
    idx.add(rng.normal(size=(3, 4)))
    with pytest.raises(DimensionMismatchError):
        idx.search(np.zeros(5, dtype=np.float32), 1)
    with pytest.raises(ValueError):
        idx.search(np.zeros(4, dtype=np.float32), 0)
    with pytest.raises(TypeError):
        idx.batch_search(np.zeros((1, 4)), 1, nprobe=3)
    with pytest.raises(ValueError, match="NaN"):
        idx.search(np.full(4, np.nan), 1)
    with pytest.raises(ValueError, match="max_candidates"):
        FlatIndex(4, max_candidates=0)


def test_cosine_rejects_zero_vectors():
    with pytest.raises(ValueError, match="zero vector"):
        make_index("flat", 3, "cosine").add(np.zeros((1, 3)))


def test_cosine_is_scale_invariant(rng):
    idx = build(rng.normal(size=(50, 8)).astype(np.float32), Metric.COSINE)
    q = rng.normal(size=8).astype(np.float32)
    np.testing.assert_array_equal(idx.search(q, 5)[0], idx.search(q * 42, 5)[0])


def test_make_index_unknown_kind():
    with pytest.raises(ValueError, match="unknown index kind"):
        make_index("nope", 4)
