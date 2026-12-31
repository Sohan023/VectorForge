import numpy as np
import pytest

from vectorforge.distance import euclidean, normalize, pairwise, squared_l2
from vectorforge.types import Metric


def naive(queries, base, metric):
    out = np.empty((len(queries), len(base)))
    for i, q in enumerate(queries.astype(np.float64)):
        for j, x in enumerate(base.astype(np.float64)):
            if metric is Metric.L2:
                out[i, j] = np.sum((q - x) ** 2)
            elif metric is Metric.IP:
                out[i, j] = -np.dot(q, x)
            else:
                out[i, j] = 1 - np.dot(q, x) / (np.linalg.norm(q) * np.linalg.norm(x))
    return out


@pytest.mark.parametrize("metric", list(Metric))
def test_pairwise_matches_naive_loop(rng, metric):
    q = rng.normal(size=(7, 16)).astype(np.float32)
    x = rng.normal(size=(23, 16)).astype(np.float32)
    if metric is Metric.COSINE:
        got = pairwise(normalize(q), normalize(x), metric)
    else:
        got = pairwise(q, x, metric)
    np.testing.assert_allclose(got, naive(q, x, metric), rtol=1e-4, atol=1e-4)


def test_squared_l2_never_negative_for_identical_vectors(rng):
    # The expansion ||q||^2 - 2<q,x> + ||x||^2 cancels catastrophically in float32 when q ~ x
    # and norms are large: the absolute error scales with ||x||^2. We clip to >= 0 and bound
    # the error relative to the norm (this is why ground truth is computed in float64).
    x = (rng.normal(size=(50, 128)) * 100).astype(np.float32)
    d = squared_l2(x, x)
    assert (d >= 0).all()
    sq = (x.astype(np.float64) ** 2).sum(1)
    assert (np.diag(d) <= 1e-5 * sq).all()


def test_euclidean_is_the_square_root_of_squared_l2(rng):
    q = rng.normal(size=(3, 8)).astype(np.float32)
    x = rng.normal(size=(5, 8)).astype(np.float32)
    expected = [[np.linalg.norm(a.astype(np.float64) - b) for b in x] for a in q]
    np.testing.assert_allclose(euclidean(q, x), expected, rtol=1e-12)


def test_normalize_unit_rows_and_rejects_zero(rng):
    x = rng.normal(size=(5, 4)).astype(np.float32)
    np.testing.assert_allclose(np.linalg.norm(normalize(x), axis=1), 1, rtol=1e-6)
    with pytest.raises(ValueError, match="zero vector"):
        normalize(np.zeros((1, 4), dtype=np.float32))
