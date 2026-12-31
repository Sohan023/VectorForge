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
    return h.hexdigest()


def compute_ground_truth(
    ds: Dataset, k: int, verify_queries: int = VERIFY_QUERIES
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k rows and float64 distances, with a sample checked by the direct reference."""
    flat = FlatIndex(ds.dim, ds.metric)
    flat.add(ds.base)
    res = flat.batch_search(ds.queries, k)
    ids = res.ids.astype(np.int64)
    dists = row_distances(ds.base, ds.queries, ids, ds.metric)
    nq = ds.queries.shape[0]
    sample = np.random.default_rng(0).choice(nq, size=min(verify_queries, nq), replace=False)
    ref_ids, ref_d = exhaustive_search(ds.base, ds.queries[sample], k, ds.metric)
    if not (np.array_equal(ref_ids, ids[sample]) and np.array_equal(ref_d, dists[sample])):
        raise RuntimeError(f"{ds.name}: FlatIndex disagrees with the float64 reference")
    return ids, dists


def get_ground_truth(ds: Dataset, k: int = 100, cache_dir: str | Path = "data/gt") -> GroundTruth:
    if ds.gt_ids is not None and ds.gt_ids.shape[1] >= k:
        ids = ds.gt_ids[:, :k].astype(np.int64)
        return GroundTruth(ids, row_distances(ds.base, ds.queries, ids, ds.metric), "official")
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
