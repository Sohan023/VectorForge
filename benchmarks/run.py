"""Benchmark runner.

    python -m benchmarks.run benchmarks/configs/flat_baseline.yaml
    python -m benchmarks.run benchmarks/configs/flat_baseline.yaml --quick       # smoke run
    python -m benchmarks.run benchmarks/configs/flat_baseline.yaml --in-process  # no subprocesses

By default every job runs in a fresh subprocess with BLAS/Numba thread counts pinned through
environment variables. That keeps peak-memory numbers per job clean and makes thread pinning
reliable (some BLAS builds read their thread count only at start-up).

Outputs go to a new folder per run, ``<output>/<run_id>/``, and are never overwritten:
    results.csv     one row per (job, search setting)
    hardware.json   machine description
    config.yaml     copy of the config used
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

from .ground_truth import get_ground_truth
from .harness import expand_grid, hardware_info, load_job_dataset, run_job, thread_env

QUICK = {"repeats": 1, "warmup_queries": 5, "latency_queries": 20}


def build_jobs(cfg: dict[str, Any], quick: bool = False) -> list[dict[str, Any]]:
    common = {
        key: cfg[key]
        for key in ("k", "repeats", "warmup_queries", "latency_queries", "data_dir")
        if key in cfg
    }
    if quick:
        common.update(QUICK)
    threads = cfg.get("threads", 1)
    threads = threads if isinstance(threads, list) else [threads]
    jobs = []
    for ds in cfg["datasets"]:
        for idx in cfg["indexes"]:
            for build in expand_grid(idx.get("build")):
                for t in threads:
                    jobs.append(
                        {
                            **common,
                            "dataset": ds,
                            "index": idx["type"],
                            "build": build,
                            "search": idx.get("search"),
                            "threads": t,
                        }
                    )
    return jobs


def _run_isolated(job: dict[str, Any]) -> list[dict[str, Any]]:
    env = {**os.environ, **thread_env(int(job["threads"]))}
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.run", "--worker", json.dumps(job)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed for job {job}:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_config(path: str | Path, quick: bool = False, in_process: bool = False) -> Path:
    import pandas as pd

    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = Path(cfg.get("output", f"results/{path.stem}"))
    if quick:
        out = out.with_name(out.name + "-quick")
    data_dir = cfg.get("data_dir", "data")

    # Ground truth first, in this process, so its cost never pollutes a job's memory numbers.
    k = max(cfg.get("k", [1, 10, 100]))
    for ds_spec in cfg["datasets"]:
        ds = load_job_dataset(ds_spec, data_dir)
        gt = get_ground_truth(ds, k=k, cache_dir=os.path.join(data_dir, "gt"))
        print(f"[gt] {ds.name}: ready ({gt.source})")
        del ds

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    out = out / run_id
    out.mkdir(parents=True)
    jobs = build_jobs(cfg, quick)
    all_rows: list[dict[str, Any]] = []
    for i, job in enumerate(jobs, 1):
        label = f"{job['dataset'].get('name')} / {job['index']} {job['build']} / t={job['threads']}"
        print(f"[{i}/{len(jobs)}] {label}", flush=True)
        rows = run_job(job) if in_process else _run_isolated(job)
        for r in rows:
            r["run_id"] = run_id
            print(
                f"    {r['search_params']:<22} recall@10={r.get('recall@10', float('nan')):.4f}"
                f"  qps={r['qps']:.1f}  p50={r['lat_p50_ms']:.3f}ms  build={r['build_s']:.2f}s"
            )
        all_rows.extend(rows)

    csv = out / "results.csv"
    pd.DataFrame(all_rows).to_csv(csv, index=False)
    threads = cfg.get("threads", 1)
    (out / "hardware.json").write_text(
        json.dumps({"run_id": run_id, **hardware_info(threads)}, indent=2)
    )
    shutil.copyfile(path, out / "config.yaml")
    print(f"wrote {len(all_rows)} rows to {csv}")
    return csv


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("config", nargs="?")
    p.add_argument("--quick", action="store_true", help="1 repeat, few latency queries")
    p.add_argument("--in-process", action="store_true", help="do not spawn worker processes")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker:
        print(json.dumps(run_job(json.loads(args.worker))))
        return
    if not args.config:
        p.error("config is required")
    run_config(args.config, quick=args.quick, in_process=args.in_process)


if __name__ == "__main__":
    main()
