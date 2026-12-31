"""Exhaustive float64 search vs official SIFT10K ground truth. Skipped without the dataset."""

from pathlib import Path

import numpy as np
import pytest

from benchmarks.ground_truth import compute_ground_truth
from vectorforge.datasets import load_dataset
from vectorforge.reference import row_distances

pytestmark = pytest.mark.skipif(
    not Path("data/siftsmall/siftsmall_base.fvecs").exists(), reason="SIFT10K not downloaded"
)


def test_reference_matches_official_ground_truth_by_distance():
    ds = load_dataset("siftsmall")
    ids, dists = compute_ground_truth(ds, 100)
    official = row_distances(ds.base, ds.queries, ds.gt_ids, ds.metric)
    # distances must agree exactly; ids may differ only where distances tie
    np.testing.assert_array_equal(dists, official)
    np.testing.assert_array_equal(ids[:, :10], ds.gt_ids[:, :10])
