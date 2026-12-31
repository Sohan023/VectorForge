"""Plots and a matched-recall summary for one benchmark run (reads only measured results).

    python -m benchmarks.plots results/hnsw_comparison/<run_id>

Writes ``<run>/plots/*.png`` and ``<run>/summary.md``. Every value comes from that run's
``results.csv``; nothing is interpolated or simulated. "Matched recall" picks the fastest
*measured* setting whose Recall@10 reaches the target. Which plots are drawn depends on the
indexes in the run (IVF: nprobe and list sizes; HNSW: ef_search, graph, build parameters).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

# Validated categorical slots 1-3 (dataviz reference palette, light surface) and text inks.
# Three series per chart at most; more configurations are split into facets.
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TARGETS = (0.90, 0.95, 0.99)
KNOB = {"ivf": "nprobe", "hnsw": "ef_search"}
FLAT = "Flat (exact)"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "font.size": 9,
    }
)


def _label(index: str, build: dict) -> str:
    if index == "flat":
        return FLAT
    if index == "ivf":
        return f"IVF nlist={build['nlist']}"
    if index == "hnsw":
        return f"HNSW M={build.get('M', 16)} efc={build.get('ef_construction', 200)}"
    return index


def load(run: Path) -> pd.DataFrame:
    df = pd.read_csv(run / "results.csv")
    search = [json.loads(s) for s in df["search_params"]]
    build = [json.loads(s) for s in df["build_params"]]
    df["nprobe"] = [s.get("nprobe") for s in search]
    df["ef_search"] = [s.get("ef_search") for s in search]
    df["knob"] = [s.get(KNOB.get(i, ""), np.nan) for s, i in zip(search, df["index"], strict=True)]
    df["nlist"] = [b.get("nlist") for b in build]
    df["M"] = [b.get("M", 16) if i == "hnsw" else None for b, i in zip(build, df["index"],
                                                                     strict=True)]
    df["efc"] = [b.get("ef_construction", 200) if i == "hnsw" else None
                 for b, i in zip(build, df["index"], strict=True)]
    df["config"] = [_label(i, b) for i, b in zip(df["index"], build, strict=True)]
    df["panel"] = [
        f"{d.split('-q')[0]} ({m})" for d, m in zip(df["dataset"], df["metric"], strict=True)
    ]
    df["bytes_per_vector"] = df["index_bytes"] / df["n"]
    return df


def _panels(df: pd.DataFrame, title: str):
    panels = list(dict.fromkeys(df["panel"]))
    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    return panels, fig, axes.ravel()


def _lines(sub: pd.DataFrame, configs: list[str] | None = None):
    """(colour, label, rows sorted by knob) per approximate configuration, colour by entity."""
    configs = configs or [c for c in dict.fromkeys(sub["config"]) if c != FLAT]
    for i, cfg in enumerate(configs[: len(SERIES)]):
        g = sub[sub["config"] == cfg].sort_values("knob")
        if not g.empty:
            yield SERIES[i], cfg, g


def _save(fig, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / name, dpi=150)
    plt.close(fig)


def _tradeoff_axes(ax, sub: pd.DataFrame, x: str, configs: list[str] | None = None,
                   labelled: str | None = None) -> None:
    """Recall@10 against ``x``; knob labels on every series, or only on ``labelled``."""
    for color, cfg, g in _lines(sub, configs):
        ax.plot(g[x], g["recall@10"], color=color, lw=2, marker="o", ms=5, label=cfg)
        if labelled is not None and cfg != labelled:
            continue
        reach = g.index[g["recall@10"] >= 0.95]
        picks = [g.index[0]] + ([reach[0]] if len(reach) else [])
        for _, r in g.loc[picks].iterrows():  # selective labels: first, first >= 0.95
            dy = -9 if labelled else -9 - 9 * SERIES.index(color)  # stagger between series
            ax.annotate(f"{int(r['knob'])}", (r[x], r["recall@10"]), fontsize=7, color=INK2,
                        xytext=(3, dy), textcoords="offset points")
    f = sub[sub["config"] == FLAT]
    if not f.empty:
        ax.plot(f[x], f["recall@10"], ls="none", marker="s", ms=7, color=INK, label=FLAT)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Recall@10")


def plot_tradeoff(df: pd.DataFrame, out: Path, x: str, xlabel: str, title: str, name: str):
    knobs = " / ".join(KNOB[i] for i in KNOB if (df["index"] == i).any())
    panels, fig, axes = _panels(df, f"Recall@10 vs {title} (point labels: {knobs})")
    for ax, panel in zip(axes, panels, strict=False):
        _tradeoff_axes(ax, df[df["panel"] == panel], x)
        ax.set_title(panel, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.02, 1.04)
    axes[0].legend(loc="lower left" if x == "lat_p50_ms" else "lower right")
    _save(fig, out, name)


def plot_vs_knob(df: pd.DataFrame, out: Path, index: str, y: str, ylabel: str, name: str,
                 log_y: bool) -> None:
    part = df[df["index"] == index]
    knob = KNOB[index]
    panels, fig, axes = _panels(part, f"{ylabel} vs {knob}")
    for ax, panel in zip(axes, panels, strict=False):
        sub = part[part["panel"] == panel]
        for color, cfg, g in _lines(sub):
            ax.plot(g["knob"], g[y], color=color, lw=2, marker="o", ms=5, label=cfg)
        if y.startswith("ndis") or y == "candidates":
            n = sub["n"].iloc[0]
            ax.axhline(n, color=INK2, lw=1, ls="--")
            ax.annotate("Flat: N per query", (sub["knob"].min(), n), fontsize=7, color=INK2,
                        xytext=(2, 3), textcoords="offset points")
        ax.set_xscale("log", base=2)
        if log_y:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(panel, loc="left")
        ax.set_xlabel(f"{knob} ({'lists searched' if index == 'ivf' else 'result-list size'})")
        ax.set_ylabel(ylabel)
    axes[0].legend()
    _save(fig, out, name)


def plot_cluster_sizes(df: pd.DataFrame, out: Path) -> None:
    rows = df.dropna(subset=["list_sizes"])
    if rows.empty:
        return
    rows = rows.drop_duplicates(["panel", "config"])
    n = len(rows)
    cols = min(4, n)
    nr = int(np.ceil(n / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(3.4 * cols, 2.7 * nr), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax, (_, r) in zip(axes.ravel(), rows.iterrows(), strict=False):
        sizes = np.array(json.loads(r["list_sizes"]))
        st = json.loads(r["index_stats"])
        ax.hist(sizes, bins=40, color=SERIES[0], edgecolor="white", linewidth=0.5)
        ax.axvline(sizes.mean(), color=INK, lw=1, ls="--")
        ax.set_title(f"{r['panel']}\n{r['config']}", loc="left", fontsize=8)
        ax.set_xlabel("vectors per list")
        ax.set_ylabel("lists")
        ax.annotate(
            f"imbalance {st['imbalance_factor']:.2f}\nmax/mean {st['max_mean_ratio']:.1f}"
            f"\nempty {st['list_empty']}",
            (0.97, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=7, color=INK2,
        )
    fig.suptitle("List sizes (dashed: mean)", color=INK, fontsize=11, x=0.01, ha="left")
    _save(fig, out, "cluster_sizes.png")


def plot_hnsw_graph(df: pd.DataFrame, out: Path) -> None:
    """Layer-0 out-degree distribution and layer sizes, one row per HNSW build (max 6)."""
    rows = df[df["index"] == "hnsw"].drop_duplicates(["panel", "config"]).head(6)
    if rows.empty:
        return
    fig, axes = plt.subplots(len(rows), 2, figsize=(8.4, 2.5 * len(rows)), squeeze=False)
    for (ax_d, ax_l), (_, r) in zip(axes, rows.iterrows(), strict=True):
        st = json.loads(r["index_stats"])
        hist = np.array(st["degree0_hist"])
        ax_d.bar(np.arange(hist.size), hist, width=0.8, color=SERIES[0])
        ax_d.grid(axis="x", visible=False)
        ax_d.axvline(st["degree0_mean"], color=INK, lw=1, ls="--")
        ax_d.set_title(f"{r['panel']}, {r['config']}", loc="left", fontsize=8)
        ax_d.set_xlabel(f"layer-0 out-degree (limit {2 * st['M']}; dashed: mean)")
        ax_d.set_ylabel("nodes")
        ax_d.annotate(f"reachable {100 * st['layer0_reachable']:.2f}%\n"
                      f"no in-links {st['in_degree0_zero']}",
                      (0.03, 0.95), xycoords="axes fraction", va="top", fontsize=7, color=INK2)
        sizes = st["layer_sizes"]
        ax_l.bar(np.arange(len(sizes)), sizes, width=0.6, color=SERIES[0])
        ax_l.grid(axis="x", visible=False)
        ax_l.set_yscale("log")
        ax_l.yaxis.set_minor_formatter(NullFormatter())
        for i, v in enumerate(sizes):
            ax_l.annotate(f"{v:,}", (i, v), ha="center", fontsize=7, color=INK2,
                          xytext=(0, 2), textcoords="offset points")
        ax_l.set_xticks(np.arange(len(sizes)))
        ax_l.set_xlabel("layer")
        ax_l.set_ylabel("nodes (log)")
        ax_l.set_title("nodes per layer", loc="left", fontsize=8)
    fig.suptitle("HNSW graph structure", color=INK, fontsize=11, x=0.01, ha="left")
    _save(fig, out, "hnsw_graph.png")


def plot_hnsw_build(df: pd.DataFrame, out: Path) -> None:
    """Build-parameter study: one facet varies M, one varies ef_construction (3 series each)."""
    h = df[df["index"] == "hnsw"]
    if h["M"].nunique() < 2 and h["efc"].nunique() < 2:
        return
    base_m = h["M"].mode().iloc[0]
    base_efc = h["efc"].mode().iloc[0]
    by_m = h[h["efc"] == base_efc].sort_values("M")
    by_efc = h[h["M"] == base_m].sort_values("efc")
    flat = df[df["index"] == "flat"]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8))
    for row, (part, key, name) in enumerate(((by_m, "M", "M"), (by_efc, "efc", "ef_construction"))):
        ax_t, ax_b = axes[row]
        configs = list(dict.fromkeys(part["config"]))
        shared = part[(part["M"] == base_m) & (part["efc"] == base_efc)]["config"].iloc[0]
        _tradeoff_axes(ax_t, pd.concat([part, flat]), "qps", configs, labelled=shared)
        ax_t.set_title(f"Recall@10 vs QPS, varying {name}", loc="left")
        ax_t.set_xlabel("QPS (batch, log scale)")
        ax_t.legend(loc="lower left")
        builds = part.drop_duplicates("config")
        x = np.arange(len(builds))
        ax_b.bar(x, builds["build_s"], width=0.55, color=SERIES[0])
        ax_b.grid(axis="x", visible=False)
        ax_b.set_xticks(x, [f"{name}={int(v)}" for v in builds[key]])
        ax_b.set_ylabel("build time, s")
        for i, (_, r) in enumerate(builds.iterrows()):
            ax_b.annotate(f"{r['build_s']:.0f} s\n{r['bytes_per_vector']:.0f} B/vec",
                          (i, r["build_s"]), ha="center", fontsize=7, color=INK2,
                          xytext=(0, 2), textcoords="offset points")
        ax_b.set_ylim(0, builds["build_s"].max() * 1.35)
        ax_b.set_title(f"Build time and index memory, varying {name}", loc="left")
    fig.suptitle(f"HNSW build parameters ({h['panel'].iloc[0]}; raw vectors: "
                 f"{h['raw_bytes'].iloc[0] / h['n'].iloc[0]:.0f} B/vec; point labels: "
                 f"ef_search, on M={int(base_m)} efc={int(base_efc)})",
                 color=INK, fontsize=11, x=0.01, ha="left")
    _save(fig, out, "hnsw_build_params.png")


def _fastest(part: pd.DataFrame, target: float, col: str = "recall@10") -> pd.Series | None:
    ok = part[part[col] >= target]
    return None if ok.empty else ok.loc[ok["qps"].idxmax()]


def summary(df: pd.DataFrame) -> str:
    lines = _summary_table(df, "recall@10", "R@10")
    if "recall@100" in df and df.loc[df["index"] != "flat", "recall@100"].notna().any():
        lines += ["", *_summary_table(df, "recall@100", "R@100")]
    flats = df[df["index"] == "flat"].drop_duplicates("panel")
    flat_qps = (f"{r['panel']} {r['qps']:.0f}" for _, r in flats.iterrows())
    lines += ["", "Flat QPS: " + ", ".join(flat_qps)]
    return "\n".join(lines) + "\n"


def _summary_table(df: pd.DataFrame, col: str, name: str) -> list[str]:
    lines = [
        f"| Data | Index | Target {name} | Fastest measured setting | {name} | QPS "
        "| Speed-up vs Flat | p50 ms | Distances/query |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for panel in dict.fromkeys(df["panel"]):
        sub = df[df["panel"] == panel]
        flat = sub[sub["index"] == "flat"]
        flat_qps = flat["qps"].iloc[0] if not flat.empty else np.nan
        for index in ("ivf", "hnsw"):
            part = sub[sub["index"] == index]
            if part.empty:
                continue
            for t in TARGETS:
                r = _fastest(part, t, col)
                if r is None:
                    lines.append(f"| {panel} | {index} | {t:.2f} | not reached | | | | | |")
                    continue
                lines.append(
                    f"| {panel} | {index} | {t:.2f} | {r['config']}, {KNOB[index]}="
                    f"{int(r['knob'])} | {r[col]:.3f} | {r['qps']:.0f} | "
                    f"{r['qps'] / flat_qps:.1f}x | {r['lat_p50_ms']:.2f} | "
                    f"{r['ndis_per_query']:.0f} |"
                )
    return lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="a results/<name>/<run_id> folder")
    args = p.parse_args(argv)
    df = load(args.run)
    out = args.run / "plots"
    out.mkdir(exist_ok=True)
    many_hnsw = df.loc[df["index"] == "hnsw", "config"].nunique() > len(SERIES)
    if not many_hnsw:  # a build-parameter study gets its own faceted figure instead
        plot_tradeoff(df, out, "qps", "QPS (batch, log scale)", "QPS", "recall_vs_qps.png")
        plot_tradeoff(df, out, "lat_p50_ms", "p50 latency, ms (single query, log scale)",
                      "latency", "recall_vs_latency.png")
    if (df["index"] == "ivf").any():
        plot_vs_knob(df, out, "ivf", "recall@10", "Recall@10", "nprobe_vs_recall.png", False)
        plot_vs_knob(df, out, "ivf", "ndis_screen_per_query", "Candidates per query",
                     "nprobe_vs_candidates.png", True)
        plot_cluster_sizes(df, out)
    if (df["index"] == "hnsw").any():
        if not many_hnsw:
            plot_vs_knob(df, out, "hnsw", "recall@10", "Recall@10", "ef_vs_recall.png", False)
            plot_vs_knob(df, out, "hnsw", "ndis_per_query", "Distance computations per query",
                         "ef_vs_distances.png", True)
        plot_hnsw_graph(df, out)
        plot_hnsw_build(df, out)
    (args.run / "summary.md").write_text(summary(df), encoding="utf-8")
    print(f"wrote plots to {out} and {args.run / 'summary.md'}")


if __name__ == "__main__":
    main()
