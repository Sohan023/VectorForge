# Module 2: Inverted File Index (IVF)

## What was built
| File | Purpose |
|---|---|
| `vectorforge/kmeans.py` | K-Means++ seeding, Lloyd iterations, empty-cluster repair, spherical variant, `CentroidScorer` |
| `vectorforge/ivf.py` | `IVFIndex`: training, contiguous inverted lists, `nprobe` search, statistics |
| `vectorforge/_ivf_kernels.py` | Numba screening kernel (the NumPy backend in `ivf.py` is the reference) |
| `vectorforge/storage.py` | New `VectorStore.reorder` with a dense id → row array (rows move, ids never change) |
| `benchmarks/plots.py` | Plots and matched-recall summary from a run's CSV |
| `benchmarks/configs/ivf_nprobe_sweep.yaml`, `ivf_nlist_sweep.yaml` | Experiments A–E |

Design reasoning: [DESIGN_NOTES.md](../../DESIGN_NOTES.md#module-2-ivf).

## Requirements
| Requirement | Status |
|---|---|
| ANN algorithm faster than exhaustive search (ACM) | Done: 5.8–15× batch QPS over certified Flat on SIFT 100K at Recall@10 0.89–0.99 |
| Own K-Means with K-Means++ seeding | Done, no external clustering |
| Configurable `nlist` / `nprobe` | Done, validated (1 ≤ nprobe ≤ nlist) |
| Efficient candidate retrieval | Done: contiguous lists, compiled screening |
| Distance counters | Done: `centroid` / `screen` / `rerank` / `fallback`, summing to `ndis` |
| Cluster imbalance analysis | Done: sizes, imbalance factor, max/mean, empty lists |
| Deterministic, reproducible | Done: seeded sample and seeding; same seed → same centroids |
| Recall–latency trade-off | Done: two configs, five datasets, plots |
| Same engine interface | Done: `Index` subclass, `make_index("ivf", ...)`, harness integration |
| L2 and cosine | Done (cosine via spherical K-Means); IP supported with heuristic cells |

## Correctness (tests)
- **`nprobe = nlist` equals `FlatIndex` byte for byte:**
  - for L2, IP and cosine;
  - for k = 1, 10 and 100;
  - on both backends;
  - with ties, duplicates, large offsets (10⁴), nearly parallel cosine vectors, and the fallback.
- **Exact among the probed candidates:** at partial `nprobe`, results match a brute-force search restricted to the probed lists.
- **Index structure:**
  - every vector sits in exactly one list, and in its nearest one;
  - ids map back to the original vectors after the row reorder;
  - lists keep insertion order.
- **Behaviour:**
  - recall never decreases as `nprobe` grows, including ties at the centroid-selection boundary;
  - single and batch queries agree;
  - incremental adds with custom ids give the same results as a bulk add;
  - retraining re-assigns the stored vectors.
- **K-Means:**
  - inertia is non-increasing;
  - every point is assigned to its nearest centroid;
  - empty-cluster repair works;
  - identical or duplicated points are handled;
  - assignment is the same at any chunk size;
  - invalid inputs are rejected.
- **Benchmarks:** every `nprobe = nlist` row in the runs below has Recall@10 = 1.000.

## Results

> **Evaluation status (pre-Module 3 audit).** Every configuration in this note was chosen *and* reported on the same queries (SIFT queries 0–999, SIFT10K's 100 queries, and the synthetic held-out queries). These are **development (tuning) results**: "fastest setting reaching 0.95" is selected on the queries it is measured on, so it is optimistic. The queries are never in the base set, so this is not train/test contamination of the index, but it is selection on the evaluation set. From Module 3 on, these queries are the `dev` split; a disjoint `test` split (SIFT queries 5000–9999, fresh synthetic queries) is held back for the final evaluation in Module 4. See [DESIGN_NOTES.md](../../DESIGN_NOTES.md#evaluation-integrity-dev-and-test-queries).
- **Setup:** 1 thread, plugged in, k = 10, 1,000 held-out queries.
- **Sources:**
  - `results/ivf_nprobe_sweep/20261231-120715-0375ea/`;
  - `results/ivf_nlist_sweep/20261231-120339-ce2974/` (searched at k = 100).
- Plots are in each run's `plots/` folder, and `summary.md` has the matched-recall tables. The original configuration snapshots and measurements are preserved. The active experiment names were updated during the Module 2 audit.

### A. Flat vs IVF, SIFT 100K
| Index | Recall@1 | Recall@10 | QPS (batch) | Speed-up | p50 / p95 / p99 ms (single query) | Distances per query | Build (train) | Index memory |
|---|---|---|---|---|---|---|---|---|
| Flat (certified exact) | 1.000 | 1.000 | 498 | 1× | 6.11 / 6.99 / 7.73 | 100,026 | 0.1 s | 50.0 MB |
| IVF nlist=1024, nprobe=16 | 0.938 | 0.891 | 7,556 | 15.2× | 0.48 / 0.83 / 0.99 | 2,875 | 23.3 s (22.5 s) | 52.1 MB |
| IVF nlist=1024, nprobe=32 | 0.979 | 0.967 | 4,877 | 9.8× | 0.54 / 0.78 / 0.95 | 4,649 | same index | 52.1 MB |
| IVF nlist=1024, nprobe=64 | 0.998 | 0.991 | 2,895 | 5.8× | 0.69 / 1.02 / 1.27 | 8,050 | same index | 52.1 MB |
| IVF nlist=256, nprobe=16 | 0.981 | 0.972 | 2,439 | 4.9× | 0.87 / 1.17 / 1.32 | 7,297 | 2.8 s (2.3 s) | 51.4 MB |

- **Distance computations** fall 12–35×.
  - Example: at nprobe = 16, a query makes 1,024 centroid distances, screens 1,841 candidates and re-ranks about 10.
  - QPS gains less than that, because centroid scoring and fixed per-query work remain.
- **Memory overhead** is +4%: an insertion-order array, the dense id map and the centroids.
- **Training is the price.**
  - nlist = 1024 takes 23 s to build, against 0.1 s for Flat.
  - At nprobe = 16 it pays off after about 12K queries: 23.3 s ÷ (1/498 − 1/7,556 s per query).
- **Searching every list is slower than Flat:** 227 vs 498 QPS. Flat scores whole chunks with one BLAS GEMM, while IVF screens list by list. IVF only helps when it skips most of the data.

### B. nprobe sensitivity, SIFT 100K
| nprobe | nlist=256: R@10 / QPS / candidates | nlist=1024: R@10 / QPS / candidates |
|---|---|---|
| 1 | 0.409 / 12,909 / 482 | 0.322 / 25,070 / 119 |
| 4 | 0.764 / 6,060 / 1,860 | 0.635 / 14,923 / 474 |
| 16 | 0.972 / 2,439 / 7,031 | 0.891 / 7,556 / 1,841 |
| 64 | 1.000 / 728 / 25,994 | 0.991 / 2,895 / 7,016 |
| all lists | 1.000 / 241 / 100,000 | 1.000 / 227 / 100,000 |

Candidates grow linearly with nprobe, as the plot `nprobe_vs_candidates.png` shows. Recall saturates well before all lists are searched.

### C. nlist sensitivity, SIFT 100K (searched at k = 100)
| nlist | Train | Imbalance factor | max/mean | Fastest R@10 ≥ 0.95 | Fastest R@10 ≥ 0.99 | R@100 at that setting |
|---|---|---|---|---|---|---|
| 256 | 1.7 s | 1.23 | 3.0 | nprobe 16: 1,923 QPS | nprobe 32: 1,257 QPS | 0.988 |
| 1024 | 21.5 s | 1.24 | 4.1 | nprobe 32: 2,061 QPS | nprobe 64: 1,541 QPS | 0.973 |
| 4096 | 81.6 s | 1.50 | 6.4 | nprobe 64: 2,283 QPS | nprobe 128: 1,557 QPS | 0.964 |

- **More lists:**
  - fewer candidates at equal recall (13.6K → 7.0K → 4.1K at R@10 ≥ 0.99);
  - roughly linearly longer training;
  - more imbalance;
  - more centroid scoring per query.
- **Gains at k = 100:** beyond nlist = 1024 the QPS gain is small. The re-rank of 100+ survivors per query also costs more, which is why QPS here is lower than in A.
- **Flat at k = 100** in this run: 571 QPS.

### D. Data distribution (nlist = 1024, nprobe = 16, about 1.7–1.9K candidates per query)
| Data | Recall@10 | Imbalance factor | Fastest R@10 ≥ 0.95 vs Flat |
|---|---|---|---|
| Synthetic clustered (64 blobs) | 0.997 | 1.47 | 11.4× |
| SIFT | 0.891 | 1.24 | 9.8× |
| Synthetic uniform | 0.165 | 1.21 | not reached below nprobe = nlist (0.3×) |

- **What drives recall:** recall depends on how well cells match the data's structure, not on balance.
- **Uniform data:** 128-d uniform data is nearly balanced but has no structure. A query's neighbours are spread over many cells: searching 59% of the data (nlist 256, nprobe 128) reached only 0.889, slower than Flat.
- **Clustered data:** imbalance is highest at nlist = 256 (1.68), because 64 natural blobs are split into 256 cells unevenly. Recall is still near 1 by nprobe = 8.

### E. Cosine (synthetic clustered, spherical K-Means)
| Setting | Recall@10 | QPS | Speed-up vs Flat (686 QPS) |
|---|---|---|---|
| nlist 256, nprobe 4 | 0.981 | 7,621 | 11.1× |
| nlist 1024, nprobe 16 | 0.996 | 7,163 | 10.4× |

Cosine IVF uses the same float32-normalised representation as its ground truth. Numerically near-identical raw embeddings can change order when converted to that representation.

## Cluster imbalance: what it costs
- **Imbalance factor** = nlist · Σ sᵢ² / N², which is 1.0 for equal lists.
- **Measured:** 1.2–1.7 here. The factor is exact for the *first* probed list of a query distributed like the data (that list is chosen with probability proportional to its size), so it predicts 20–70% more candidates than a balanced index at nprobe = 1. Checked against the CSV: SIFT 100K, nlist 1024 predicts 1.235 and measured 118.7 candidates at nprobe = 1 against a mean list of 97.7, a ratio of 1.215. Later probes are less affected (ratio 1.18 at nprobe = 16).
- **Largest lists:** the largest list is 3–8.5× the mean (4.1× for SIFT 100K at nlist = 1024; 8.5× for SIFT10K at nlist = 1024, only about 10 vectors per list).
- **Effect on p99:** queries that land in the largest lists set the p99. SIFT nlist = 1024, nprobe = 16 has a p99 2.1× its p50.
- **Empty lists:** none in any build.

## Known limitations
- **Training time:** single-threaded training grows with nlist. nlist 4096 on 100K takes 82 s; SIFT1M (Module 4) will need multiple threads or a smaller sample.
- **Adds:** every `add()` re-sorts and moves all rows, at O(N log N + N·d). Add in large batches.
- **Single-query latency:** about 0.3–0.9 ms, mostly fixed NumPy call overhead. Batch search is where the compiled kernel pays off.
- **IP lists are heuristic:** for IP, list selection by largest inner product with the centroid is a heuristic (not measured in the benchmarks; tests cover exactness only).
- **First compiled call:** the first search in a process loads or compiles the Numba kernel. That took about 2 s cached and 15 s uncached; it is recorded as `first_query_ms` and excluded from timing.
- **No deletes or persistence yet.** Both are planned for Module 5.
