import numpy as np
import pytest

from vectorforge.datasets import (
    load_dataset,
    make_clustered,
    read_fvecs,
    read_ivecs,
    split_holdout,
    write_fvecs,
    write_ivecs,
)


def test_fvecs_roundtrip_with_offset_and_count(tmp_path, rng):
    x = rng.normal(size=(10, 6)).astype(np.float32)
    p = tmp_path / "x.fvecs"
    write_fvecs(p, x)
    np.testing.assert_array_equal(read_fvecs(p), x)
    np.testing.assert_array_equal(read_fvecs(p, count=3, offset=4), x[4:7])


def test_ivecs_roundtrip(tmp_path):
    x = np.arange(12, dtype=np.int32).reshape(3, 4)
    p = tmp_path / "x.ivecs"
    write_ivecs(p, x)
    np.testing.assert_array_equal(read_ivecs(p), x)


def test_corrupt_file_rejected(tmp_path):
    p = tmp_path / "bad.fvecs"
    np.array([4, 1, 2], dtype=np.int32).tofile(p)
    with pytest.raises(ValueError):
        read_fvecs(p)


def test_synthetic_is_deterministic():
    np.testing.assert_array_equal(make_clustered(100, 8, seed=3), make_clustered(100, 8, seed=3))
    assert not np.array_equal(make_clustered(100, 8, seed=3), make_clustered(100, 8, seed=4))


def test_holdout_is_disjoint_and_complete(rng):
    x = np.arange(100, dtype=np.float32).reshape(50, 2)
    base, q = split_holdout(x, 10, seed=1)
    assert base.shape == (40, 2) and q.shape == (10, 2)
    rows = {tuple(r) for r in base} | {tuple(r) for r in q}
    assert len(rows) == 50


def test_synthetic_dataset_has_no_official_gt():
    ds = load_dataset("synthetic-clustered", n_base=200, n_queries=20, dim=8, seed=0)
    assert ds.base.shape == (200, 8) and ds.queries.shape == (20, 8)
    assert ds.gt_ids is None and "n200" in ds.name


def test_subset_rows_keep_file_ids(tmp_path, rng, monkeypatch):
    """A base subset is the first n rows, so row i of the subset is file vector i (id i)."""
    from vectorforge import datasets as dsm

    root = tmp_path / "siftsmall"
    root.mkdir()
    base = rng.integers(0, 50, size=(40, 128)).astype(np.float32)
    write_fvecs(root / "siftsmall_base.fvecs", base)
    write_fvecs(root / "siftsmall_query.fvecs", base[:3] + 1)
    write_ivecs(root / "siftsmall_groundtruth.ivecs", np.zeros((3, 100), dtype=np.int32))
    full = dsm.load_dataset("siftsmall", data_dir=tmp_path)
    sub = dsm.load_dataset("siftsmall", data_dir=tmp_path, n_base=25, n_queries=2)
    assert full.gt_ids is not None and full.info["official_gt"]
    assert sub.gt_ids is None and not sub.info["official_gt"]  # official GT invalid for subsets
    np.testing.assert_array_equal(sub.base, base[:25])
    assert sub.name != full.name  # separate ground-truth cache keys


def test_synthetic_test_queries_are_fresh_samples_of_the_same_blobs():
    kw = dict(n_base=2000, n_queries=50, dim=8, seed=0)
    dev = load_dataset("synthetic-clustered", **kw)
    test = load_dataset("synthetic-clustered", query_split="test", **kw)
    np.testing.assert_array_equal(dev.base, test.base)  # same index, different queries
    assert dev.name != test.name and test.name.endswith("-test")
    seen = {r.tobytes() for r in np.vstack([dev.base, dev.queries])}
    assert not any(r.tobytes() in seen for r in test.queries)
    # Same distribution: every test query is close to some base point's blob.
    nearest = ((test.queries[:, None, :] - dev.base[None]) ** 2).sum(-1).min(1)
    far = ((test.queries[:, None, :] + 100 - dev.base[None]) ** 2).sum(-1).min(1)
    assert nearest.max() < far.min()
    uni = load_dataset("synthetic-uniform", query_split="test", **kw)
    assert not np.array_equal(uni.queries, load_dataset("synthetic-uniform", **kw).queries)


def test_texmex_query_splits_are_disjoint(tmp_path, rng):
    from vectorforge import datasets as dsm

    root = tmp_path / "sift"
    root.mkdir()
    base = rng.normal(size=(30, 4)).astype(np.float32)
    queries = np.arange(10000 * 4, dtype=np.float32).reshape(10000, 4)
    gt = np.tile(np.arange(10000, dtype=np.int32)[:, None], (1, 100))
    write_fvecs(root / "sift_base.fvecs", base)
    write_fvecs(root / "sift_query.fvecs", queries)
    write_ivecs(root / "sift_groundtruth.ivecs", gt)
    dev = dsm.load_dataset("sift", data_dir=tmp_path, n_queries=20)
    test = dsm.load_dataset("sift", data_dir=tmp_path, n_queries=20, query_split="test")
    np.testing.assert_array_equal(dev.queries, queries[:20])
    np.testing.assert_array_equal(test.queries, queries[5000:5020])
    np.testing.assert_array_equal(test.gt_ids[:, 0], np.arange(5000, 5020))  # GT rows follow
    assert test.name == dev.name + "-test"
    with pytest.raises(ValueError):
        dsm.load_dataset("sift", data_dir=tmp_path, n_queries=5001)  # would reach test pool
    with pytest.raises(ValueError):
        dsm.load_dataset("sift", data_dir=tmp_path, query_split="final")


def test_siftsmall_has_no_test_split(tmp_path):
    with pytest.raises(ValueError, match="development"):
        load_dataset("siftsmall", data_dir=tmp_path, query_split="test")
