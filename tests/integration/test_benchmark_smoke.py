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
    assert len(df) == 5  # flat + IVF and HNSW at two settings each
    row = df[df["index"] == "flat"].iloc[0]
    assert row["recall@10"] == 1.0
    assert row["recall_tie@10"] == 1.0
    assert row["ndis_per_query"] == row["n"] + 10 + 16  # full scan + re-rank pool
    assert row["ndis_screen_per_query"] == row["n"]
    assert row["gt_source"] == "cache"  # the runner computes ground truth before the jobs
    assert row["qps"] > 0 and row["lat_p99_ms"] >= row["lat_p50_ms"]
    assert row["index_bytes"] >= row["raw_bytes"]
    assert row["peak_rss_after_search_bytes"] >= row["peak_rss_after_build_bytes"]

    ivf = df[df["index"] == "ivf"].set_index("search_params")
    full, part = ivf.loc['{"nprobe": 16}'], ivf.loc['{"nprobe": 2}']
    assert full["recall@10"] == 1.0  # every list probed: identical to exact search
    assert part["ndis_screen_per_query"] < full["ndis_screen_per_query"] == full["n"]
    assert part["ndis_centroid_per_query"] == 16
    assert full["train_s"] > 0 and full["build_s"] >= full["train_s"]
    assert isinstance(ivf["list_sizes"].dropna().iloc[0], str)  # stored once per build

    hnsw = df[df["index"] == "hnsw"].set_index("search_params")
    wide, narrow = hnsw.loc['{"ef_search": 64}'], hnsw.loc['{"ef_search": 8}']
    assert wide["recall@10"] >= 0.99 and narrow["recall@10"] <= wide["recall@10"]
    assert wide["ndis_rerank_per_query"] == 64  # ef = max(ef_search, k) results re-ranked
    assert wide["hops_per_query"] > 0 and wide["candidates_per_query"] >= 64
    assert wide["jit_s"] >= 0 and pd.isna(wide["train_s"]) and wide["build_s"] > 0
    stats = __import__("json").loads(wide["index_stats"])
    assert stats["layer_sizes"][0] == wide["n"] and stats["graph_bytes"] > 0
