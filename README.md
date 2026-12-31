# VectorForge

A vector search engine built from scratch for the ACM Student Chapter IIT Roorkee project: exact search plus approximate nearest-neighbour (ANN) indexes, written with NumPy (Numba where profiling justifies it). No FAISS, hnswlib, Annoy or scikit-learn neighbour search is used.

**Status:** Module 1 (foundation) is complete. IVF and HNSW come in Module 2. See [docs/PLAN.md](docs/PLAN.md).

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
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
`FlatIndex` is exact: it screens every vector in float32 with BLAS, uses a proven bound on the rounding error to discard only vectors that cannot be in the top-k, and re-ranks the rest in float64. Results equal an exhaustive float64 search (ties go to the lowest row). Details: [DESIGN_NOTES.md](DESIGN_NOTES.md).

Distances follow one convention: **smaller is closer** (squared L2, `-inner product`, `1 - cosine`).

## Tests
```powershell
python -m pytest
```
The SIFT10K ground-truth test runs only after the dataset has been downloaded (the first benchmark run downloads it).

## Benchmarks
```powershell
python -m benchmarks.run benchmarks/configs/smoke.yaml          # seconds, synthetic data
python -m benchmarks.run benchmarks/configs/baseline.yaml       # downloads SIFT10K (~5 MB)
python -m benchmarks.run benchmarks/configs/baseline_sift1m.yaml  # downloads SIFT1M (~160 MB)
```
- Each run writes `results.csv`, `hardware.json` and `config.yaml` to `results/<name>/<run_id>/`.
- Each job runs in its own process with pinned thread counts.
- Recorded per row:
  - `recall@k` (ID-based) and `recall_tie@k` (counts equal-distance ties as hits)
  - latency (mean, p50, p95, p99) and QPS
  - distance computations per query and build time
  - memory: raw vectors, index bytes, current and peak RSS
- Each run's hardware record includes CPU, versions, threads and power state. Run final benchmarks plugged in, because timings on battery vary 2–3×.

## Layout
```
vectorforge/   engine: types, distance, storage, base interface, flat index, float64 reference, datasets
benchmarks/    ground truth, harness, runner, configs
tests/         unit + integration
docs/          project plan and one note per module
results/       benchmark CSVs (committed)
```
