import numpy as np
import pytest

import benchmarks.ground_truth as gt_module
from benchmarks.ground_truth import get_ground_truth
from vectorforge.datasets import Dataset, load_dataset
from vectorforge.reference import exhaustive_search, row_distances
from vectorforge.types import Metric


def test_cache_invalidates_on_data_or_method_change(tmp_path, monkeypatch):
    ds = load_dataset("synthetic-clustered", n_base=300, n_queries=10, dim=8, seed=0)
    first = get_ground_truth(ds, k=5, cache_dir=tmp_path)
    assert first.source == "computed"
    assert get_ground_truth(ds, k=5, cache_dir=tmp_path).source == "cache"
    ds.base = ds.base[::-1].copy()  # same name, different data
    changed = get_ground_truth(ds, k=5, cache_dir=tmp_path)
    assert changed.source == "computed"
    assert not np.array_equal(changed.ids, first.ids)
    monkeypatch.setattr(gt_module, "METHOD", "something-else")
    assert get_ground_truth(ds, k=5, cache_dir=tmp_path).source == "computed"


def test_ground_truth_is_correct_for_large_close_vectors(tmp_path, rng):
    x = (10_000 + rng.normal(size=(1010, 16))).astype(np.float32)
    ds = Dataset("large-close", base=x[:1000], queries=x[1000:], metric=Metric.L2)
    gt = get_ground_truth(ds, k=10, cache_dir=tmp_path)
    for i, q in enumerate(ds.queries.astype(np.float64)):
        d = ((ds.base.astype(np.float64) - q) ** 2).sum(axis=1)
        np.testing.assert_array_equal(gt.ids[i], np.argsort(d, kind="stable")[:10])


@pytest.mark.parametrize("metric", list(Metric))
def test_block_size_does_not_change_results(rng, metric):
    base = np.repeat(rng.normal(size=(60, 7)), 3, axis=0).astype(np.float32)  # ties across blocks
    queries = rng.normal(size=(9, 7)).astype(np.float32)
    whole = exhaustive_search(base, queries, 10, metric)
    tiny = exhaustive_search(base, queries, 10, metric, max_block_bytes=1)
    np.testing.assert_array_equal(whole[0], tiny[0])
    np.testing.assert_array_equal(whole[1], tiny[1])
    np.testing.assert_allclose(row_distances(base, queries, whole[0], metric), whole[1], rtol=1e-12)


def test_row_distances_marks_padding(rng):
    x = rng.normal(size=(4, 3)).astype(np.float32)
    assert np.isinf(row_distances(x, x[:1], np.array([[0, -1]]), Metric.L2)[0]).tolist() == [
        False,
        True,
    ]


def test_cosine_ground_truth_cross_check_passes(rng):
    # The sampled check compares FlatIndex with the reference on the stored (normalised)
    # vectors; comparing against distances of the raw vectors failed on rounding alone.
    x = (rng.normal(size=(520, 16)) * 50 + 3).astype(np.float32)
    ds = Dataset(name="cos", base=x[:500], queries=x[500:], metric=Metric.COSINE)
    ids, dists = gt_module.compute_ground_truth(ds, 10)
    assert ids.shape == (20, 10) and np.all(np.diff(dists, axis=1) >= 0)



def test_nearly_parallel_cosine_ground_truth(rng):
    center = rng.normal(size=(1, 16))
    x = (center + rng.normal(scale=1e-7, size=(520, 16))).astype(np.float32)
    ds = Dataset("near-parallel", x[:500], x[500:], Metric.COSINE)
    ids, dists = gt_module.compute_ground_truth(ds, 10)
    assert ids.shape == (20, 10)
    assert np.all(np.diff(dists, axis=1) >= 0)
    assert np.all(dists >= 0)
