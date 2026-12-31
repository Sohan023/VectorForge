"""End-to-end: config -> ground truth -> jobs -> CSV. Runs in-process on synthetic data."""

import pandas as pd
import yaml

from benchmarks.run import run_config


def test_smoke_config_runs_end_to_end(tmp_path):
    cfg = yaml.safe_load(open("benchmarks/configs/smoke.yaml"))
    cfg["output"] = str(tmp_path / "out")
    cfg["data_dir"] = str(tmp_path / "data")
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    csv = run_config(cfg_path, in_process=True)
    df = pd.read_csv(csv)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["recall@10"] == 1.0
    assert row["recall_tie@10"] == 1.0
    assert row["ndis_per_query"] == row["n"] + 10 + 16  # full scan + re-rank pool
    assert row["gt_source"] == "cache"  # the runner computes ground truth before the jobs
    assert row["qps"] > 0 and row["lat_p99_ms"] >= row["lat_p50_ms"]
    assert row["index_bytes"] >= row["raw_bytes"]
    assert row["peak_rss_after_search_bytes"] >= row["peak_rss_after_build_bytes"]
