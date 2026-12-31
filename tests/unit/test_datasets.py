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
