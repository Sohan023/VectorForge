import numpy as np
import pytest

from benchmarks.harness import expand_grid, recall_at_k, tie_aware_recall_at_k


def test_expand_grid():
    assert expand_grid(None) == [{}]
    assert expand_grid({}) == [{}]
    assert expand_grid({"a": [1, 2], "b": 3}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]
    assert expand_grid([{"a": 1}, {"b": [2, 3]}]) == [{"a": 1}, {"b": 2}, {"b": 3}]


def test_recall_at_k():
    truth = np.array([[1, 2, 3], [4, 5, 6]])
    found = np.array([[3, 9, 1], [7, 8, 4]])
    assert recall_at_k(found, truth, 3) == pytest.approx(3 / 6)
    assert recall_at_k(found, truth, 1) == pytest.approx(0.0)
    assert recall_at_k(truth, truth, 3) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(found, truth, 4)


def test_tie_aware_recall():
    truth = np.array([[1.0, 2.0, 2.0]])

    def recall(ids, dists):
        return tie_aware_recall_at_k(np.array([ids]), np.array([dists]), truth, 3)

    assert recall([7, 8, 9], [1.0, 2.0, 2.0]) == 1.0  # other ids at the same distances
    assert recall([7, 8, 9], [1.0, 2.0, 2.5]) == pytest.approx(2 / 3)  # one is farther
    assert recall([7, -1, -1], [1.0, np.inf, np.inf]) == pytest.approx(1 / 3)  # padding
    assert recall([7, 7, 7], [1.0, 1.0, 1.0]) == pytest.approx(1 / 3)  # one id, one hit
    assert recall([7, 8, 7], [1.0, 2.0, 1.0]) == pytest.approx(2 / 3)


def test_tie_aware_recall_tolerance_scales_with_the_data():
    far = tie_aware_recall_at_k(np.array([[5]]), np.array([[1e-7]]), np.array([[1e-9]]), 1)
    assert far == 0.0  # 100x too far is a miss, however small the numbers are


def test_tie_aware_recall_distinguishes_near_zero_distances():
    truth = np.array([[1e-15]])
    found = np.array([[2e-15]])
    assert tie_aware_recall_at_k(np.array([[3]]), found, truth, 1) == 0.0
