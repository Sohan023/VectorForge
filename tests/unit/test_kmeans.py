import numpy as np
import pytest

from vectorforge.datasets import make_clustered
from vectorforge.distance import normalize
from vectorforge.kmeans import CentroidScorer, kmeans, nearest_centroids


def brute_nearest(x, c):
    d = ((x[:, None, :].astype(np.float64) - c[None].astype(np.float64)) ** 2).sum(-1)
    return d.argmin(1)


def objective(x, c, labels):
    return float(((x.astype(np.float64) - c[labels].astype(np.float64)) ** 2).sum())


def test_recovers_well_separated_blobs():
    centres = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype=np.float32)
    rng = np.random.default_rng(0)
    x = np.concatenate([c + rng.normal(size=(50, 2)) for c in centres]).astype(np.float32)
    res = kmeans(x, 4, seed=3)
    assert res.converged and res.n_empty == 0
    # every blob forms exactly one cluster
    groups = res.labels.reshape(4, 50)
    assert all(len(set(g)) == 1 for g in groups) and len({g[0] for g in groups}) == 4
    gap = np.linalg.norm(centres[:, None, :] - res.centroids[None], axis=2).min(axis=1)
    assert np.all(gap < 0.5)  # every true centre has a found centroid next to it


def test_deterministic_for_a_seed_and_different_across_seeds(rng):
    x = rng.normal(size=(500, 8)).astype(np.float32)
    a, b, c = kmeans(x, 10, seed=1), kmeans(x, 10, seed=1), kmeans(x, 10, seed=2)
    np.testing.assert_array_equal(a.centroids, b.centroids)
    np.testing.assert_array_equal(a.labels, b.labels)
    assert not np.array_equal(a.centroids, c.centroids)


def test_inertia_is_non_increasing_and_matches_labels(rng):
    x = make_clustered(3000, 16, n_clusters=20, seed=4)
    res = kmeans(x, 32, seed=0, max_iter=50, tol=0)
    h = np.array(res.inertia_history)
    assert np.all(np.diff(h) <= 1e-6 * h[:-1])  # Lloyd: monotone up to float32 assignment
    # Internally inertia is computed on centred float32 coordinates; recomputing it from the raw
    # data and the float32 centroids differs only by that rounding (measured: 2e-9 relative).
    assert res.inertia == pytest.approx(objective(x, res.centroids, res.labels), rel=1e-7)
    assert res.inertia <= h[0]


def test_assignment_is_nearest_centroid(rng):
    x = rng.normal(size=(400, 12)).astype(np.float32)
    res = kmeans(x, 16, seed=0)
    np.testing.assert_array_equal(res.labels, brute_nearest(x, res.centroids))


def test_large_offsets_cluster_as_well_as_centred_data(rng):
    # Centring keeps the float32 expansion accurate far from the origin.
    x = make_clustered(2000, 16, n_clusters=8, cluster_std=0.5, seed=1)
    near = kmeans(x, 8, seed=5)
    far = kmeans(x + np.float32(1e5), 8, seed=5)
    np.testing.assert_array_equal(near.labels, far.labels)
    assert far.inertia == pytest.approx(near.inertia, rel=1e-3)


def test_empty_clusters_are_repaired_without_raising_inertia(rng):
    # Start from a bad seeding: duplicate centres leave clusters empty after one assignment.
    x = rng.normal(size=(300, 4)).astype(np.float32)
    res = kmeans(x, 30, seed=0, max_iter=30, tol=0)
    assert res.n_empty == 0
    from vectorforge import kmeans as km

    c = np.repeat(x[:1], 30, axis=0).copy()
    labels, _ = km._assign(x, c, "l2", 1 << 20)
    cost = km._point_costs(x, c, labels, "l2", 1 << 20)
    before = cost.sum()
    repaired = km._repair_empty(x, c, labels, cost, 30)
    assert repaired == 29
    assert np.bincount(labels, minlength=30).min() >= 1
    assert km._point_costs(x, c, labels, "l2", 1 << 20).sum() <= before


def test_identical_vectors_leave_extra_clusters_empty():
    x = np.ones((50, 3), dtype=np.float32)
    res = kmeans(x, 4, seed=0)
    assert res.inertia == 0 and res.n_empty == 3
    assert np.bincount(res.labels, minlength=4).max() == 50


def test_duplicates_and_few_distinct_points(rng):
    pts = rng.normal(size=(3, 5)).astype(np.float32)
    x = np.repeat(pts, 40, axis=0)
    res = kmeans(x, 3, seed=0)
    assert res.inertia == pytest.approx(0, abs=1e-9)
    assert sorted(np.bincount(res.labels)) == [40, 40, 40]


def test_sample_size_trains_on_a_subset(rng):
    x = rng.normal(size=(1000, 6)).astype(np.float32)
    res = kmeans(x, 5, sample_size=200, seed=0)
    assert res.labels.size == 200
    np.testing.assert_array_equal(
        res.centroids, kmeans(x, 5, sample_size=200, seed=0).centroids
    )


def test_spherical_objective(rng):
    x = normalize(make_clustered(1000, 16, n_clusters=6, seed=2))
    res = kmeans(x, 6, objective="spherical", seed=0)
    np.testing.assert_allclose(np.linalg.norm(res.centroids, axis=1), 1, rtol=1e-5)
    best = np.argmax(x @ res.centroids.T, axis=1)
    np.testing.assert_array_equal(res.labels, best)
    expected = float((1 - np.einsum("ij,ij->i", x, res.centroids[res.labels])).sum())
    assert res.inertia == pytest.approx(expected, rel=1e-5)
    h = np.array(res.inertia_history)
    assert np.all(np.diff(h) <= 1e-6 * h[:-1] + 1e-9)
    with pytest.raises(ValueError, match="unit-length"):
        kmeans(x * 2, 6, objective="spherical")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"k": 0}, "positive"),
        ({"k": 101}, "cannot form"),
        ({"k": 2, "max_iter": 0}, "max_iter"),
        ({"k": 2, "tol": -1}, "tol"),
        ({"k": 2, "objective": "manhattan"}, "objective"),
        ({"k": 2, "sample_size": 0}, "sample_size"),
    ],
)
def test_invalid_arguments(rng, kwargs, match):
    with pytest.raises(ValueError, match=match):
        kmeans(rng.normal(size=(100, 3)), **kwargs)


def test_rejects_non_finite_training_data():
    with pytest.raises(ValueError, match="NaN"):
        kmeans(np.array([[0.0, np.nan], [1, 1]]), 1)


def test_nearest_centroids_ranks_and_chunks(rng):
    x = rng.normal(size=(300, 8)).astype(np.float32)
    c = rng.normal(size=(20, 8)).astype(np.float32)
    d = ((x[:, None, :].astype(np.float64) - c[None]) ** 2).sum(-1)
    top = nearest_centroids(x, c, 5)
    np.testing.assert_array_equal(top, np.argsort(d, axis=1, kind="stable")[:, :5])
    small = CentroidScorer(c).nearest(x, 5, max_chunk_bytes=200)  # one row per chunk
    np.testing.assert_array_equal(top, small)
    np.testing.assert_array_equal(nearest_centroids(x, c, 50)[:, :20].shape, (300, 20))
    ip = nearest_centroids(x, c, 3, metric="ip")
    np.testing.assert_array_equal(ip, np.argsort(-(x @ c.T), axis=1, kind="stable")[:, :3])


def test_memory_bounded_assignment_gives_same_result(rng):
    x = rng.normal(size=(2000, 8)).astype(np.float32)
    a = kmeans(x, 16, seed=0)
    b = kmeans(x, 16, seed=0, max_chunk_bytes=4096)
    np.testing.assert_array_equal(a.labels, b.labels)
    np.testing.assert_allclose(a.centroids, b.centroids, rtol=1e-6)



def test_centroid_ties_have_nested_probe_sets():
    # Several equally close centroids fall across the argpartition boundary.
    c = np.array([[2, 3], [2, -1], [-1, 2], [-1, 3], [1, -2], [2, 3], [-1, 0],
                  [-3, 1], [1, -1], [-3, 3], [-1, 3], [-3, 1], [-3, -2], [2, 2],
                  [-3, 0], [-1, 3], [0, 1], [2, 0], [1, 3], [2, 0], [-3, -2],
                  [2, 0], [3, 3], [-2, -1], [-1, 2]], dtype=np.float32)
    # A zero centroid mean makes the float32 screening ties exact.
    c = np.concatenate([c, -c.sum(axis=0, keepdims=True)])
    q = np.array([[2, 0]], dtype=np.float32)
    scorer = CentroidScorer(c)
    expected = np.argsort(((c - q) ** 2).sum(axis=1), kind="stable")
    for nprobe in range(1, len(c) + 1):
        np.testing.assert_array_equal(scorer.nearest(q, nprobe)[0], expected[:nprobe])
