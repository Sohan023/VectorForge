import numpy as np
import pytest

from vectorforge.storage import VectorStore
from vectorforge.types import DimensionMismatchError, DuplicateIdError


def test_auto_ids_and_growth(rng):
    s = VectorStore(4, initial_capacity=2)
    a = s.add(rng.normal(size=(3, 4)))
    b = s.add(rng.normal(size=(5, 4)))
    assert a.tolist() == [0, 1, 2] and b.tolist() == [3, 4, 5, 6, 7]
    assert len(s) == 8 and s.vectors.shape == (8, 4)
    assert s.vectors.flags.c_contiguous and s.vectors.dtype == np.float32


def test_growth_preserves_vectors_ids_and_norms(rng):
    s = VectorStore(5, initial_capacity=1)
    x = rng.normal(size=(37, 5)).astype(np.float32)
    ids = rng.permutation(1000)[:37]
    for lo in range(0, 37, 4):  # many small adds force several doublings
        s.add(x[lo : lo + 4], ids=ids[lo : lo + 4])
    np.testing.assert_array_equal(s.vectors, x)
    np.testing.assert_array_equal(s.ids, ids)
    np.testing.assert_array_equal(s.get(ids[::-1]), x[::-1])
    np.testing.assert_allclose(s.sq_norms, (x.astype(np.float64) ** 2).sum(1), rtol=1e-5)


def test_custom_ids_roundtrip(rng):
    s = VectorStore(3)
    x = rng.normal(size=(3, 3)).astype(np.float32)
    s.add(x, ids=np.array([10, 5, 99]))
    np.testing.assert_array_equal(s.get(np.array([99, 10])), x[[2, 0]])
    np.testing.assert_allclose(s.sq_norms, (x.astype(np.float64) ** 2).sum(1), rtol=1e-5)
    assert s.add(rng.normal(size=(1, 3))).tolist() == [100]


def test_duplicate_ids_rejected(rng):
    s = VectorStore(2)
    s.add(rng.normal(size=(2, 2)), ids=np.array([1, 2]))
    with pytest.raises(DuplicateIdError):
        s.add(rng.normal(size=(1, 2)), ids=np.array([2]))
    with pytest.raises(DuplicateIdError):
        s.add(rng.normal(size=(2, 2)), ids=np.array([7, 7]))
    assert len(s) == 2


@pytest.mark.parametrize("bad", [np.array([-1]), np.array([1.5])])
def test_invalid_ids_rejected(rng, bad):
    s = VectorStore(2)
    with pytest.raises((ValueError, TypeError)):
        s.add(rng.normal(size=(1, 2)), ids=bad)


def test_validation(rng):
    s = VectorStore(4)
    with pytest.raises(DimensionMismatchError):
        s.add(rng.normal(size=(2, 3)))
    with pytest.raises(ValueError, match="NaN"):
        s.add(np.full((1, 4), np.nan))
    with pytest.raises(ValueError):
        s.add(np.empty((0, 4)))


def test_auto_ids_keep_no_id_map_until_custom_ids_arrive(rng):
    s = VectorStore(3)
    s.add(rng.normal(size=(4, 3)))
    s.add(rng.normal(size=(2, 3)), ids=np.array([4, 5]))  # still equal to the rows
    assert s._id_to_row is None
    plain = s.nbytes()
    assert plain == 6 * (3 * 4 + 4 + 8)
    np.testing.assert_array_equal(s.rows_for(np.array([5, 0])), [5, 0])
    with pytest.raises(KeyError):
        s.rows_for(np.array([6]))
    with pytest.raises(DuplicateIdError):
        s.add(rng.normal(size=(1, 3)), ids=np.array([2]))
    s.add(rng.normal(size=(1, 3)), ids=np.array([100]))  # now a map is needed
    assert s._id_to_row is not None and s.nbytes() > plain + 3 * 4 + 4 + 8
    np.testing.assert_array_equal(s.rows_for(np.array([100, 3])), [6, 3])
    assert s.add(rng.normal(size=(1, 3))).tolist() == [101]
    assert s.contains(101) and not s.contains(7)


def test_bulk_add_allocates_exactly(rng):
    s = VectorStore(2, initial_capacity=4)
    s.add(rng.normal(size=(1000, 2)))
    assert s.allocated_bytes() == 1000 * (2 * 4 + 4 + 8)
    s.add(rng.normal(size=(1, 2)))  # a small append doubles for amortised O(1)
    assert s._data.shape[0] == 2000


def test_empty_store():
    s = VectorStore(3)
    assert len(s) == 0 and s.vectors.shape == (0, 3) and s.nbytes() == 0
    with pytest.raises(KeyError):
        s.rows_for(np.array([0]))


def test_rejects_vectors_that_could_overflow():
    with pytest.raises(ValueError, match="too large"):
        VectorStore(2).add(np.array([[3e19, 0]]))


def test_reorder_moves_rows_but_keeps_ids(rng):
    x = rng.normal(size=(6, 3)).astype(np.float32)
    s = VectorStore(3)
    s.add(x)
    s.reorder(np.array([5, 4, 3, 2, 1, 0]))
    np.testing.assert_array_equal(s.vectors, x[::-1])
    np.testing.assert_array_equal(s.ids, [5, 4, 3, 2, 1, 0])
    np.testing.assert_array_equal(s.get(np.array([0, 5])), x[[0, 5]])
    assert s._id_to_row is None and s._row_of_id is not None  # dense array map, no dict
    assert s.nbytes() == 6 * (3 * 4 + 4 + 8) + 6 * 8
    s.add(rng.normal(size=(2, 3)))  # auto ids stay dense
    assert s.ids[-2:].tolist() == [6, 7] and s.rows_for(np.array([7])).tolist() == [7]
    with pytest.raises(DuplicateIdError):
        s.add(rng.normal(size=(1, 3)), ids=np.array([3]))
    s.reorder(np.argsort(s.ids))  # back to ids == rows
    assert s._row_of_id is None
    with pytest.raises(ValueError, match="permutation"):
        s.reorder(np.array([0, 0, 1, 2, 3, 4, 5, 6]))


def test_reorder_with_custom_ids(rng):
    s = VectorStore(2)
    x = rng.normal(size=(4, 2)).astype(np.float32)
    s.add(x, ids=np.array([40, 10, 30, 20]))
    s.reorder(np.array([1, 3, 2, 0]))
    np.testing.assert_array_equal(s.ids, [10, 20, 30, 40])
    np.testing.assert_array_equal(s.get(np.array([40, 10])), x[[0, 1]])
    assert s.rows_for(np.array([30])).tolist() == [2]
