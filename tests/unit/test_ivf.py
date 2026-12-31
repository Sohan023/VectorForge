"""IVFIndex: structure, exactness when every list is probed, approximation otherwise."""

import numpy as np
import pytest

from vectorforge import EmptyIndexError, FlatIndex, IVFIndex, Metric, NotTrainedError, make_index
from vectorforge.datasets import make_clustered
from vectorforge.ivf import list_size_stats

BACKENDS = ["numba", "numpy"]


def build(x, metric=Metric.L2, nlist=16, **kw):
    idx = IVFIndex(x.shape[1], metric, nlist=nlist, **kw)
    idx.train(x)
    idx.add(x)
    return idx


def flat(x, metric=Metric.L2):
    f = FlatIndex(x.shape[1], metric)
    f.add(x)
    return f


def assert_same(a, b):
    np.testing.assert_array_equal(a.ids, b.ids)
    np.testing.assert_array_equal(a.distances, b.distances)


@pytest.fixture(scope="module")
def data():
    x = make_clustered(3000, 16, n_clusters=12, seed=7)
    return x[:2900], x[2900:]


# ---- structure ---------------------------------------------------------------------------


def test_every_vector_is_in_exactly_one_correct_list(data):
    base, _ = data
    idx = build(base)
    off, sizes = idx.list_offsets, idx.list_sizes()
    assert off[0] == 0 and off[-1] == len(base) and np.all(sizes >= 0)
    # ids are a permutation of 0..n-1: nothing lost or duplicated
    np.testing.assert_array_equal(np.sort(idx.store.ids), np.arange(len(base)))
    # each row's vector is the original vector of its id, and sits in its nearest list
    np.testing.assert_array_equal(idx.store.vectors, base[idx.store.ids])
    labels = np.repeat(np.arange(idx.nlist), sizes)
    d = ((idx.store.vectors[:, None, :] - idx.centroids[None]) ** 2).sum(-1)
    assert np.all(d[np.arange(len(base)), labels] <= d.min(axis=1) + 1e-3)


def test_lists_keep_insertion_order_and_get_returns_original_vectors(data):
    base, _ = data
    idx = build(base)
    for lst in range(idx.nlist):
        ids = idx.store.ids[idx.list_offsets[lst] : idx.list_offsets[lst + 1]]
        assert np.all(np.diff(ids) > 0)
    picks = np.array([0, 5, 2899, 1234])
    np.testing.assert_array_equal(idx.store.get(picks), base[picks])


def test_stats_and_memory(data):
    base, _ = data
    idx = build(base)
    st = idx.stats()
    assert st["kind"] == "ivf" and st["nlist"] == 16 and st["trained"]
    assert st["list_min"] <= st["list_mean"] <= st["list_max"]
    assert st["imbalance_factor"] >= 1.0 and st["kmeans_iterations"] >= 1
    raw = base.nbytes + len(base) * (4 + 8)  # vectors + norms + ids
    # int32 insertion order, int64 dense id map (rows were reordered), offsets, centroids x2
    overhead = len(base) * (4 + 8) + (16 + 1) * 8 + 2 * 16 * 16 * 4
    assert idx.memory_bytes() == raw + overhead
    assert idx.store._id_to_row is None  # dense ids: an array map, never a dict


def test_list_size_stats_formula():
    st = list_size_stats(np.array([2, 2, 2, 2]))
    assert st["imbalance_factor"] == 1.0 and st["max_mean_ratio"] == 1.0
    st = list_size_stats(np.array([8, 0, 0, 0]))
    assert st["imbalance_factor"] == 4.0 and st["list_empty"] == 3


# ---- exactness -------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("metric", list(Metric))
def test_probing_all_lists_equals_flat(data, metric, backend):
    base, queries = data
    idx = build(base, metric, backend=backend)
    for k in (1, 10, 100):
        ref = flat(base, metric).batch_search(queries, k)
        assert_same(idx.batch_search(queries, k, nprobe=idx.nlist), ref)


@pytest.mark.parametrize("metric", list(Metric))
def test_backends_agree_at_every_nprobe(data, metric):
    base, queries = data
    a, b = build(base, metric, backend="numba"), build(base, metric, backend="numpy")
    for nprobe in (1, 3, 8, 16):
        ra = a.batch_search(queries, 10, nprobe=nprobe)
        rb = b.batch_search(queries, 10, nprobe=nprobe)
        assert_same(ra, rb)
        assert ra.counters["screen"] == rb.counters["screen"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_results_are_exact_among_probed_candidates(data, backend):
    base, queries = data
    idx = build(base, backend=backend)
    res = idx.batch_search(queries, 10, nprobe=2)
    probes = idx._scorer.nearest(queries, 2)
    for i, q in enumerate(queries):
        rows = idx._candidates(probes[i])
        cand_ids = idx.store.ids[rows]
        d = ((base[cand_ids].astype(np.float64) - q) ** 2).sum(1)
        order = np.lexsort((cand_ids, d))[:10]
        np.testing.assert_array_equal(res.ids[i], cand_ids[order])
    assert res.counters["screen"] == sum(idx._candidates(p).size for p in probes)


@pytest.mark.parametrize("backend", BACKENDS)
def test_large_closely_spaced_vectors(rng, backend):
    x = (1e4 + rng.normal(size=(2030, 24))).astype(np.float32)
    idx = build(x[:2000], nlist=8, backend=backend)
    assert_same(idx.batch_search(x[2000:], 10, nprobe=8), flat(x[:2000]).batch_search(x[2000:], 10))


@pytest.mark.parametrize("backend", BACKENDS)
def test_ties_and_duplicates_follow_insertion_order(rng, backend):
    base = rng.integers(0, 4, size=(1500, 4)).astype(np.float32)  # heavy ties and duplicates
    queries = rng.integers(0, 4, size=(40, 4)).astype(np.float32)
    idx = build(base, nlist=8, backend=backend)
    assert_same(idx.batch_search(queries, 20, nprobe=8), flat(base).batch_search(queries, 20))


@pytest.mark.parametrize("backend", BACKENDS)
def test_fallback_path(rng, backend):
    x = (1e6 + rng.normal(size=(1010, 8))).astype(np.float32)
    idx = build(x[:1000], nlist=4, max_candidates=20, backend=backend)
    res = idx.batch_search(x[1000:], 5, nprobe=4)
    assert_same(res, flat(x[:1000]).batch_search(x[1000:], 5))
    assert res.counters["fallback"] == 10 * 1000


# ---- search behaviour ------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_single_and_batch_queries_agree(data, backend):
    base, queries = data
    idx = build(base, backend=backend)
    batch = idx.batch_search(queries[:20], 10, nprobe=3)
    for i, q in enumerate(queries[:20]):
        ids, d = idx.search(q, 10, nprobe=3)
        np.testing.assert_array_equal(ids, batch.ids[i])
        np.testing.assert_array_equal(d, batch.distances[i])


def test_recall_grows_with_nprobe(data):
    base, queries = data
    idx = build(base, nlist=32)
    truth = flat(base).batch_search(queries, 10).ids
    recalls = []
    for p in (1, 2, 4, 8, 16, 32):
        found = idx.batch_search(queries, 10, nprobe=p).ids
        recalls.append(np.mean([len(set(a) & set(b)) for a, b in zip(found, truth, strict=True)]))
    assert recalls == sorted(recalls) and recalls[-1] == 10


def test_valid_unique_sorted_results_and_counters(data):
    base, queries = data
    idx = build(base, nlist=16)
    res = idx.batch_search(queries, 10, nprobe=4)
    for ids, d in zip(res.ids, res.distances, strict=True):
        valid = ids[ids >= 0]
        assert len(set(valid)) == len(valid) and np.all((valid >= 0) & (valid < len(base)))
        assert np.all(np.diff(d) >= 0)
    c = res.counters
    assert c["centroid"] == len(queries) * 16 and sum(c.values()) == res.ndis
    assert c["screen"] < len(queries) * len(base)


def test_fewer_candidates_than_k_are_padded(rng):
    x = np.concatenate([rng.normal(0, 1, (5, 3)), rng.normal(100, 1, (200, 3))]).astype(np.float32)
    idx = build(x, nlist=2)
    ids, d = idx.search(x[0], 10, nprobe=1)  # its list holds the 5 isolated points
    assert sorted(ids[:5]) == [0, 1, 2, 3, 4]
    assert ids[5:].tolist() == [-1] * 5 and np.isinf(d[5:]).all()


def test_incremental_add_and_custom_ids(data):
    base, queries = data
    idx = IVFIndex(16, nlist=16)
    idx.train(base)
    ids = np.arange(len(base)) * 3 + 7
    for part in np.array_split(np.arange(len(base)), 5):
        idx.add(base[part], ids=ids[part])
    once = build(base)
    res, ref = idx.batch_search(queries, 10, nprobe=4), once.batch_search(queries, 10, nprobe=4)
    np.testing.assert_array_equal(res.ids, ids[ref.ids])
    np.testing.assert_array_equal(res.distances, ref.distances)
    np.testing.assert_array_equal(idx.store.get(ids[[0, 99]]), base[[0, 99]])


def test_retraining_reassigns_stored_vectors(data):
    base, queries = data
    idx = build(base, nlist=8)
    idx.train(base[::2])
    assert idx.list_offsets[-1] == len(base)
    for start, stop in zip(idx.list_offsets[:-1], idx.list_offsets[1:], strict=True):
        assert np.all(np.diff(idx.store.ids[start:stop]) > 0)
    assert_same(idx.batch_search(queries, 5, nprobe=8), flat(base).batch_search(queries, 5))


def test_cosine_rejects_zero_vectors_and_is_scale_invariant(data):
    base, queries = data
    idx = build(base, Metric.COSINE)
    with pytest.raises(ValueError, match="zero vector"):
        idx.add(np.zeros((1, 16)))
    a = idx.batch_search(queries, 5, nprobe=4)
    b = idx.batch_search(queries * 7, 5, nprobe=4)
    np.testing.assert_array_equal(a.ids, b.ids)


# ---- validation ------------------------------------------------------------------------------


def test_untrained_and_empty_index(data):
    base, _ = data
    idx = IVFIndex(16, nlist=4)
    with pytest.raises(NotTrainedError):
        idx.add(base)
    with pytest.raises(EmptyIndexError):
        idx.search(base[0], 1)
    idx.train(base)
    with pytest.raises(EmptyIndexError):
        idx.search(base[0], 1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"nlist": 0}, "nlist"),
        ({"nlist": 2.5}, "nlist"),
        ({"nlist": 4, "nprobe": 0}, "nprobe"),
        ({"nlist": 4, "nprobe": 5}, "nprobe"),
        ({"nlist": 8, "train_size": 4}, "train_size"),
        ({"nlist": 4, "max_iter": 0}, "max_iter"),
        ({"nlist": 4, "tol": -1.0}, "tol"),
        ({"nlist": 4, "backend": "cuda"}, "backend"),
    ],
)
def test_invalid_parameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        IVFIndex(8, **kwargs)


def test_invalid_search_and_training_inputs(data):
    base, _ = data
    idx = build(base, nlist=4)
    with pytest.raises(ValueError, match="nprobe"):
        idx.search(base[0], 1, nprobe=5)
    with pytest.raises(TypeError):
        idx.search(base[0], 1, ef=3)
    with pytest.raises(ValueError, match="at least nlist"):
        IVFIndex(16, nlist=50).train(base[:10])
    with pytest.raises(ValueError, match="NaN"):
        IVFIndex(16, nlist=2).train(np.full((10, 16), np.nan))


def test_make_index_and_deterministic_build(data):
    base, queries = data
    a = make_index("ivf", 16, "l2", nlist=8, seed=3)
    b = make_index("ivf", 16, "l2", nlist=8, seed=3)
    for idx in (a, b):
        idx.train(base)
        idx.add(base)
    np.testing.assert_array_equal(a.centroids, b.centroids)
    assert_same(a.batch_search(queries, 10, nprobe=2), b.batch_search(queries, 10, nprobe=2))



@pytest.mark.parametrize("backend", BACKENDS)
def test_nearly_parallel_cosine_full_probe_matches_reference(rng, backend):
    from vectorforge.reference import exhaustive_search

    center = rng.normal(size=(1, 16))
    x = (center + rng.normal(scale=1e-7, size=(520, 16))).astype(np.float32)
    base, queries = x[:500], x[500:]
    idx = build(base, Metric.COSINE, backend=backend, nlist=8)
    f = flat(base, Metric.COSINE)
    rows, distances = exhaustive_search(f.store.vectors, f._prepare(queries, "q"), 10, f.metric)
    res = idx.batch_search(queries, 10, nprobe=idx.nlist)
    np.testing.assert_array_equal(res.ids, rows)
    np.testing.assert_array_equal(res.distances, distances.astype(np.float32))
