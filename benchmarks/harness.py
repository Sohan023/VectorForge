"""Measurement core: one *job* = one (dataset, index type, build params, threads) combination.

A job builds the index once, then evaluates every search-parameter setting on that same index
(no rebuilds during ``nprobe`` / ``ef_search`` sweeps). For each setting it records recall,
latency percentiles, QPS, distance computations and memory. See docs/PLAN.md §4 for the method.
"""

from __future__ import annotations

import itertools
import json
import os
import platform
import sys
import time
from typing import Any

import numpy as np

import vectorforge
from vectorforge import make_index
from vectorforge.datasets import Dataset, load_dataset
from vectorforge.reference import row_distances

from .ground_truth import get_ground_truth

# ---- small helpers -----------------------------------------------------------------------


def expand_grid(params: dict[str, Any] | list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """``{"a": [1, 2], "b": 3}`` -> ``[{"a": 1, "b": 3}, {"a": 2, "b": 3}]``.

    A list of dicts is expanded element by element; ``None`` / ``{}`` gives ``[{}]``.
    """
    if params is None:
        return [{}]
    if isinstance(params, list):
        return [combo for p in params for combo in expand_grid(p)]
    keys = list(params)
    values = [v if isinstance(v, list) else [v] for v in params.values()]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*values)]


def recall_at_k(found: np.ndarray, truth: np.ndarray, k: int) -> float:
    """Mean over queries of |found[:k] ∩ truth[:k]| / k."""
    if found.shape[1] < k or truth.shape[1] < k:
        raise ValueError(f"need at least {k} columns (found {found.shape}, truth {truth.shape})")
    hits = sum(
        np.intersect1d(f[:k], t[:k], assume_unique=False).size
        for f, t in zip(found, truth, strict=True)
    )
    return hits / (k * found.shape[0])


def tie_aware_recall_at_k(
    found_ids: np.ndarray, found_dists: np.ndarray, truth_dists: np.ndarray, k: int
) -> float:
    """Fraction of returned results within the true k-th distance (ties count as hits).

    ID-based recall penalises an index for returning a *different* vector at exactly the same
    distance as a ground-truth neighbour (common on integer-valued data like SIFT). Here a
    result is a hit if its float64 distance <= the true k-th distance, the same idea
    ann-benchmarks uses. An id counts once per query however often it is returned, and padding
    (id -1) never counts. ``found_dists`` are recomputed float64 distances of ``found_ids``.
    """
    if min(found_ids.shape[1], found_dists.shape[1], truth_dists.shape[1]) < k:
        raise ValueError(f"need at least {k} columns")
    ids = found_ids[:, :k]
    order = np.argsort(ids, axis=1, kind="stable")
    ordered = np.take_along_axis(ids, order, axis=1)
    first = np.ones_like(ids, dtype=bool)
    np.put_along_axis(first, order[:, 1:], ordered[:, 1:] != ordered[:, :-1], axis=1)
    kth = truth_dists[:, k - 1 : k]
    # Both sides are float64, so the tolerance only absorbs last-digit differences.
    threshold = kth + 1e-9 * np.abs(kth)
    hits = first & (ids >= 0) & (found_dists[:, :k] <= threshold)
    return float(hits.sum() / (k * ids.shape[0]))


def rss_bytes() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


def peak_rss_bytes() -> int | None:
    """Peak resident memory of this process so far (None if the platform does not expose it)."""
    import psutil

    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):  # Windows
        return int(info.peak_wset)
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except ImportError:
        return None


def hardware_info(threads: int | list[int] | None = None) -> dict[str, Any]:
    import psutil

    try:
        import numba

        numba_version: str | None = numba.__version__
    except ImportError:
        numba_version = None

    cpu = platform.processor()
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    # Laptop timings vary 2-3x with power state (measured in the Module 1 audit), so record it.
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    power_plan = None
    if sys.platform == "win32":
        import subprocess

        try:
            out = subprocess.run(
                ["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=5
            ).stdout
            power_plan = out.split("(")[-1].rstrip(")\n ") if "(" in out else out.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "power_plugged": None if battery is None else battery.power_plugged,
        "power_plan": power_plan,
        "cpu": cpu,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba_version,
        "vectorforge": vectorforge.__version__,
        "threads": threads,
        "blas_threads_env": os.environ.get("OMP_NUM_THREADS"),
    }


def thread_env(threads: int) -> dict[str, str]:
    """Environment variables that pin BLAS / OpenMP / Numba thread pools in a child process."""
    n = str(threads)
    return {
        "OMP_NUM_THREADS": n,
        "OPENBLAS_NUM_THREADS": n,
        "MKL_NUM_THREADS": n,
        "NUMBA_NUM_THREADS": n,
    }


# ---- the job ------------------------------------------------------------------------------


def load_job_dataset(spec: dict[str, Any], data_dir: str) -> Dataset:
    spec = dict(spec)
    name = spec.pop("name")
    return load_dataset(name, data_dir=data_dir, **spec)


def run_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Run one job and return one result row per search-parameter setting."""
    from threadpoolctl import threadpool_limits

    threads = int(job["threads"])
    with threadpool_limits(limits=threads):
        return _run_job(job, threads)


def _run_job(job: dict[str, Any], threads: int) -> list[dict[str, Any]]:
    data_dir = job.get("data_dir", "data")
    ks: list[int] = sorted(job.get("k", [1, 10, 100]))
    k = ks[-1]
    repeats = int(job.get("repeats", 3))
    warmup = int(job.get("warmup_queries", 50))
    n_lat = int(job.get("latency_queries", 200))

    ds = load_job_dataset(job["dataset"], data_dir)
    truth = get_ground_truth(ds, k=k, cache_dir=os.path.join(data_dir, "gt"))
    queries = ds.queries
    nq = queries.shape[0]
    n_lat = min(n_lat, nq)

    # ---- build (timed separately from search) ----
    # Memory fields: peak_rss_* are *process-lifetime* peaks, so they include dataset loading;
    # rss_* are current values. index_bytes counts only the index's own arrays.
    rss_before = rss_bytes()
    peak_before_build = peak_rss_bytes()
    index = make_index(job["index"], ds.dim, ds.metric, **job.get("build", {}))
    jit_s = None
    if hasattr(index, "warm_up"):  # compile / load compiled kernels outside the build timing
        t_jit = time.perf_counter()
        index.warm_up()
        jit_s = time.perf_counter() - t_jit
    t0 = time.perf_counter()
    train_s = None
    if getattr(index, "requires_training", False):  # IVF: K-Means on the base set
        index.train(ds.base)  # type: ignore[attr-defined]
        train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    index.add(ds.base)
    add_s = time.perf_counter() - t1
    build_s = time.perf_counter() - t0  # train + add
    rss_after_build = rss_bytes()
    peak_after_build = peak_rss_bytes()

    raw_bytes = ds.base.shape[0] * ds.dim * 4
    index_bytes = index.memory_bytes()
    stats = index.stats()
    list_sizes = index.list_sizes().tolist() if hasattr(index, "list_sizes") else None
    rows = []
    for n_setting, sp in enumerate(expand_grid(job.get("search"))):
        # Warm-up: untimed (also absorbs any remaining Numba JIT compilation). Uses queries
        # from the end of the set, so the timed latency queries (from the start) are not
        # pre-warmed in cache. They may overlap only when warmup + latency_queries > nq.
        first_query_s = None
        for i in range(min(warmup, nq)):
            t = time.perf_counter()
            index.search(queries[nq - 1 - i], k, **sp)
            if first_query_s is None:  # includes Numba JIT / cache loading on first use
                first_query_s = time.perf_counter() - t

        lat: list[float] = []
        qps_runs: list[float] = []
        res = None
        for _ in range(repeats):
            for i in range(n_lat):
                t = time.perf_counter()
                index.search(queries[i], k, **sp)
                lat.append(time.perf_counter() - t)
            t = time.perf_counter()
            res = index.batch_search(queries, k, **sp)
            qps_runs.append(nq / (time.perf_counter() - t))
        assert res is not None
        lat_ms = np.array(lat) * 1e3
        peak_after_search = peak_rss_bytes()  # read before scoring, which allocates too
        # Harness adds base vectors with automatic ids 0..n-1, so returned ids are base rows.
        valid = res.ids >= 0
        assert np.all(res.ids[valid] < ds.base.shape[0]), "returned id outside the base set"
        found_d = row_distances(ds.base, queries, res.ids, ds.metric, normalize_cosine_inputs=True)

        row: dict[str, Any] = {
            "dataset": ds.name,
            "n": ds.base.shape[0],
            "d": ds.dim,
            "nq": nq,
            "metric": ds.metric.value,
            "dataset_spec": json.dumps(job["dataset"], sort_keys=True),
            "gt_source": truth.source,
            "index": job["index"],
            "build_params": json.dumps(job.get("build", {}), sort_keys=True),
            "search_params": json.dumps(sp, sort_keys=True),
            "threads": threads,
            "k": k,
        }
        for kk in ks:
            row[f"recall@{kk}"] = round(recall_at_k(res.ids, truth.ids, kk), 6)
        for kk in ks:
            tie = tie_aware_recall_at_k(res.ids, found_d, truth.distances, kk)
            row[f"recall_tie@{kk}"] = round(tie, 6)
        row.update(
            {
                "lat_mean_ms": float(lat_ms.mean()),
                "lat_p50_ms": float(np.percentile(lat_ms, 50)),
                "lat_p95_ms": float(np.percentile(lat_ms, 95)),
                "lat_p99_ms": float(np.percentile(lat_ms, 99)),
                "qps": float(np.median(qps_runs)),
                "qps_min": float(np.min(qps_runs)),
                "qps_max": float(np.max(qps_runs)),
                "ndis_per_query": res.ndis / nq,
                **{f"ndis_{name}_per_query": v / nq for name, v in res.counters.items()},
                **{f"{name}_per_query": v / nq for name, v in res.stats.items()},
                "build_s": build_s,
                "train_s": train_s,
                "add_s": add_s,
                "first_query_ms": None if first_query_s is None else first_query_s * 1e3,
                "jit_s": jit_s,
                "raw_bytes": raw_bytes,
                "index_bytes": index_bytes,
                "overhead_bytes": index_bytes - raw_bytes,
                "rss_before_build_bytes": rss_before,
                "rss_after_build_bytes": rss_after_build,
                "peak_rss_before_build_bytes": peak_before_build,
                "peak_rss_after_build_bytes": peak_after_build,
                "peak_rss_after_search_bytes": peak_after_search,
                "disk_bytes": None,  # persistence arrives in Module 5
                "repeats": repeats,
                "latency_queries": n_lat,
                # index statistics (cluster sizes, K-Means) without the bulky per-list sizes
                "index_stats": json.dumps(stats, sort_keys=True, default=float),
                # full list sizes once per build, for the cluster-size plot
                "list_sizes": json.dumps(list_sizes) if list_sizes and n_setting == 0 else None,
            }
        )
        rows.append(row)
    return rows
