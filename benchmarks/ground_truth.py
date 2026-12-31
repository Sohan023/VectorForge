"""Ground truth for recall measurements, cached on disk.

Policy (docs/PLAN.md): the official ground truth is used only when the dataset loader marked it
valid (full official base set, original ids). Otherwise exact top-k is computed with
:class:`FlatIndex`, whose result equals an exhaustive float64 search, and a seeded sample of
queries is re-checked against the direct float64 reference (:mod:`vectorforge.reference`). Any
disagreement raises, so a broken assumption can never produce silent ground truth.

The cache stores a fingerprint of the method version, metric, base and query bytes. A file whose
fingerprint does not match is recomputed. Bump ``METHOD`` whenever the computation changes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vectorforge import FlatIndex
from vectorforge.datasets import Dataset
from vectorforge.reference import exhaustive_search, row_distances
from vectorforge.types import Metric

METHOD = "flat-certified-v1"
VERIFY_QUERIES = 20


@dataclass(frozen=True)
class GroundTruth:
    ids: np.ndarray  # (nq, k) int64, rows of ds.base
    distances: np.ndarray  # (nq, k) float64, exact, ascending
    source: str  # "official" | "computed" | "cache"


def fingerprint(ds: Dataset) -> str:
    h = hashlib.blake2b(METHOD.encode(), digest_size=16)
    for arr in (ds.base, ds.queries):
        a = np.ascontiguousarray(arr)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a.data)
    h.update(ds.metric.value.encode())
    if ds.metric is Metric.COSINE:
        h.update(b"normalized-float32-stable-cosine-v2")
    return h.hexdigest()


def compute_ground_truth(
    ds: Dataset, k: int, verify_queries: int = VERIFY_QUERIES
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k rows and float64 distances, with a sample checked by the direct reference.

    The check runs the reference on the vectors the index actually stores, which is what
    FlatIndex guarantees to match exactly (ids and distances). For L2 and IP those are the raw
    vectors. For cosine they are the float32-normalised vectors: on synthetic 100K cosine the
    float64 cosine of the raw vectors gave the same ids for 20 x 100 neighbours and distances
    within 1.4e-9, the size of the normalisation rounding.
    The returned distances use that same float32-normalised representation for cosine,
    so scores and ordering are consistent even at the precision limit.
    """
    flat = FlatIndex(ds.dim, ds.metric)
    flat.add(ds.base)
    res = flat.batch_search(ds.queries, k)
    ids = res.ids.astype(np.int64)
    dists = row_distances(ds.base, ds.queries, ids, ds.metric, normalize_cosine_inputs=True)
    nq = ds.queries.shape[0]
    sample = np.random.default_rng(0).choice(nq, size=min(verify_queries, nq), replace=False)
    stored_queries = flat._prepare(ds.queries[sample], "queries")
    ref_ids, ref_d = exhaustive_search(flat.store.vectors, stored_queries, k, ds.metric)
    same_ids = np.array_equal(flat.store.ids[ref_ids], ids[sample])
    if not (same_ids and np.array_equal(ref_d.astype(np.float32), res.distances[sample])):
        raise RuntimeError(f"{ds.name}: FlatIndex disagrees with the float64 reference")
    return ids, dists


def get_ground_truth(ds: Dataset, k: int = 100, cache_dir: str | Path = "data/gt") -> GroundTruth:
    if ds.gt_ids is not None and ds.gt_ids.shape[1] >= k:
        ids = ds.gt_ids[:, :k].astype(np.int64)
        dists = row_distances(ds.base, ds.queries, ids, ds.metric, normalize_cosine_inputs=True)
        return GroundTruth(ids, dists, "official")
    path = Path(cache_dir) / f"{ds.name}-{ds.metric.value}-k{k}.npz"
    fp = fingerprint(ds)
    if path.exists():
        with np.load(path) as cached:  # closes the file handle; arrays are read eagerly
            if "fingerprint" in cached.files and str(cached["fingerprint"]) == fp:
                return GroundTruth(cached["ids"], cached["distances"], "cache")
    ids, dists = compute_ground_truth(ds, k)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")  # atomic: never leave a half-written cache
    np.savez(tmp, ids=ids, distances=dists, fingerprint=np.array(fp))
    tmp.replace(path)
    return GroundTruth(ids, dists, "computed")
