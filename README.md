# VectorForge

A vector search engine built from scratch for the ACM Student Chapter IIT Roorkee project: exact search plus approximate nearest-neighbour (ANN) indexes, written with NumPy (Numba where profiling justifies it). No FAISS, hnswlib, Annoy or scikit-learn neighbour search is used.

**Status:** Modules 1–3 are complete: certified exact search, IVF and HNSW. Benchmarking (Module 4) is next. See [docs/PLAN.md](docs/PLAN.md).

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
On Linux/macOS, use `python3.11 -m venv .venv && source .venv/bin/activate`.

## Usage
```python
import numpy as np
from vectorforge import make_index

index = make_index("flat", dim=128, metric="l2")   # metrics: "l2", "ip", "cosine"
index.add(np.random.rand(10_000, 128).astype("float32"))
ids, distances = index.search(np.random.rand(128).astype("float32"), k=10)
batch = index.batch_search(np.random.rand(100, 128).astype("float32"), k=10)
print(batch.ids.shape, batch.ndis)   # (100, 10), distance computations performed
```
`FlatIndex` is exact: it screens every vector in float32 with BLAS, uses a proven bound on the rounding error to discard only vectors that cannot be in the top-k, and re-ranks the rest in float64. Results equal an exhaustive float64 search on the stored float32 vectors (ties go to the lowest row). Details: [DESIGN_NOTES.md](DESIGN_NOTES.md).

### IVF (approximate search)
```python
import numpy as np
from vectorforge import IVFIndex

base = np.random.rand(100_000, 128).astype("float32")
queries = np.random.rand(100, 128).astype("float32")
query = queries[0]

ivf = IVFIndex(dim=128, metric="l2", nlist=1024, nprobe=16, seed=0)  # or make_index("ivf", ...)
ivf.train(base)              # K-Means++ on a seeded sample (default 64 * nlist vectors)
ivf.add(base)                # assign to lists; more add() calls are allowed after training
ids, d = ivf.search(query, k=10)                  # uses the default nprobe
res = ivf.batch_search(queries, k=10, nprobe=64)  # more lists: higher recall, slower
print(res.counters)          # distance computations: centroid / screen / rerank / fallback
print(ivf.stats())           # list sizes, imbalance factor, K-Means iterations and inertia
```
`nlist` sets the number of K-Means cells and `nprobe` how many of them a query scans. Among the scanned vectors the result is exact; with `nprobe == nlist` it equals `FlatIndex`. Metrics: `l2`, `cosine` (spherical K-Means) and `ip`.

### HNSW (approximate graph search)
```python
from vectorforge import HNSWIndex

hnsw = HNSWIndex(dim=128, metric="l2", M=16, ef_construction=200, ef_search=64, seed=0)
hnsw.add(base)               # no training; inserts are incremental, so add() any time
ids, d = hnsw.search(query, k=10)                      # uses the default ef_search
res = hnsw.batch_search(queries, k=10, ef_search=256)  # larger ef: higher recall, slower
print(res.counters, res.stats)  # distances: descent / layer0 / rerank; hops, candidates
print(hnsw.stats())          # layer sizes, degree distribution, reachability, graph bytes
```
`M` sets the links per node (2M on layer 0), `ef_construction` the build-time search width and `ef_search` the query-time result-list size. The final candidates are re-ranked with float64 distances, so returned distances are accurate, but HNSW is approximate: a neighbour the graph search never reaches is missed. Exact duplicate vectors are stored as aliases of one graph node so every copy stays findable.

Distances follow one convention: **smaller is closer** (squared L2, `-inner product`, `1 - cosine`). Cosine rankings use the float32-normalised vectors stored by the index. Near-identical original vectors can change order during that normalisation.

## Tests
```powershell
python -m pytest
```
The SIFT10K ground-truth test runs only after the dataset has been downloaded (the first benchmark run downloads it).

## Benchmarks
```powershell
python -m benchmarks.run benchmarks/configs/smoke.yaml          # seconds, synthetic data
python -m benchmarks.run benchmarks/configs/flat_baseline.yaml       # downloads SIFT10K (~5 MB)
python -m benchmarks.run benchmarks/configs/flat_sift1m.yaml  # downloads SIFT1M (~160 MB)
python -m benchmarks.run benchmarks/configs/ivf_nprobe_sweep.yaml            # Flat vs IVF, nprobe sweeps (~15 min)
python -m benchmarks.run benchmarks/configs/ivf_nlist_sweep.yaml      # nlist sweep on SIFT 100K
python -m benchmarks.run benchmarks/configs/hnsw_comparison.yaml      # Flat vs IVF vs HNSW, 5 datasets
python -m benchmarks.run benchmarks/configs/hnsw_build_sweep.yaml     # HNSW M / ef_construction
python -m benchmarks.run benchmarks/configs/hnsw_recall100.yaml       # Recall@100 on SIFT 100K
python -m benchmarks.plots results/hnsw_comparison/<run_id>           # plots + matched-recall summary
```
- Each run writes `results.csv`, `hardware.json` and `config.yaml` to `results/<name>/<run_id>/`.
- Each job runs in its own process with pinned thread counts.
- Recorded per row:
  - `recall@k` (ID-based) and `recall_tie@k` (counts equal-distance ties as hits)
  - latency (mean, p50, p95, p99) and QPS
  - distance computations per query, split by stage (`ndis_<stage>_per_query`)
  - build time (and, for IVF, training time separately) and index statistics
  - memory: raw vectors, index bytes, current and peak RSS
- Each run's hardware record includes CPU, versions, threads and power state. Run final benchmarks plugged in, because timings on battery vary 2–3×.
- **Queries:** every dataset has a `dev` query split, used for all tuning and for the Module 2–3 experiments, and (SIFT1M subsets, synthetic data) a disjoint `test` split reserved for the final evaluation (`query_split: test` in a dataset spec). Parameters are never chosen on `test` queries.

## Layout
```
vectorforge/   engine: types, distance, storage, base interface, flat index, float64 reference,
               kmeans, ivf, hnsw (+ their Numba kernels), datasets
benchmarks/    ground truth, harness, runner, plots, configs
tests/         unit + integration
docs/          project plan and one note per module
results/       benchmark CSVs (committed)
```
