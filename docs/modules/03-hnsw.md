# Module 3: Hierarchical Navigable Small World (HNSW)

## What was built
| File | Purpose |
|---|---|
| `vectorforge/hnsw.py` | `HNSWIndex`: parameters, compact graph storage, level draws, search and insert wrappers, graph statistics |
| `vectorforge/_hnsw_kernels.py` | Numba kernels: distances, heaps, greedy descent, layer search, neighbour heuristic, insertion, batch search |
| `vectorforge/types.py` | `SearchResult.stats` (non-distance totals: graph hops, candidates examined) |
| `vectorforge/datasets.py` | `dev` / `test` query splits (pre-Module 3 audit) |
| `benchmarks/harness.py` | Untimed `warm_up()` before the build timer (`jit_s`); `<stat>_per_query` columns |
| `benchmarks/plots.py` | Generalised to Flat / IVF / HNSW: ef-search, graph-structure and build-parameter plots, matched-recall tables at R@10 and R@100 |
| `benchmarks/configs/hnsw_comparison.yaml`, `hnsw_build_sweep.yaml`, `hnsw_recall100.yaml` | Experiments A–D |
| `tests/unit/test_hnsw.py` | 23 test functions (39 cases with parameters) |

Design reasoning: [DESIGN_NOTES.md](../../DESIGN_NOTES.md#module-3-hnsw). The implementation follows Malkov and Yashunin (2018), Algorithms 1, 2 and 4; no graph library or reference implementation is used.

## Requirements
| Requirement | Status |
|---|---|
| Exponential level assignment, multilayer graph | Done: `floor(-ln U / ln M)`, seeded; layer 0 dense `(n, 2M)`, upper layers in a shared pool (no dense matrix, no per-node upper capacity) |
| Stable node ids, external id mapping | Done: node = store row (never reordered); external ids mapped in the kernel |
| Entry point and max level | Done: `entry_point`, `max_level`; tested to be on the top layer |
| Greedy descent; best-first layer 0 with heaps and visited marks | Done: candidate min-heap, bounded result max-heap, epoch-marked visited array |
| `ef_search`, top-k, single and batch | Done: `ef = max(ef_search, k)`; per-call override |
| L2, cosine, IP | Done (IP uses `-⟨q,x⟩`, as hnswlib does; it is not a metric) |
| Incremental insert, `ef_construction`, diversity heuristic | Done: Algorithm 1 with the Algorithm 4 heuristic |
| Bidirectional links with pruning, degree limits | Done: 2M on layer 0, M above; overflowing lists re-selected with the heuristic; reciprocity not forced |
| Seeded, reproducible | Done: same seed gives identical links; batch sizes do not change the graph |
| Instrumentation | Done: distances (descent / layer0 / rerank), hops, candidates, build distances, graph memory, layer sizes, degree distribution, reachability |
| Harness, factory, ground truth, result format, plots | Done: `make_index("hnsw", ...)`, same CSV columns plus HNSW statistics |
| R@10 ≥ 0.95 on SIFT 100K | **Met** on dev queries: 0.954 at ef 32, 0.988 at ef 64 |
| A ~0.99 configuration | **Met:** 0.998 at ef 128 (M 16); 0.993 at ef 64 (M 32) |
| Faster than Flat; competitive with IVF at matched recall | **Met on SIFT:** 17× Flat at 0.95, 5.5× at 0.998; 2.1× IVF at 0.95, 1.1× at ≥ 0.99. **Not met** on synthetic clustered data, where IVF is faster (see D). |

## Correctness (tests)
- **Graph invariants**, checked after every build in the tests:
  - every link points to a valid node on that layer;
  - no self-loops and no duplicate edges;
  - degrees within the limit;
  - the entry point is on the top layer;
  - layer 0 holds every non-alias node.
- **Levels:** the measured share of nodes at level ≥ 1 matches 1/M.
- **Hand-built graph:** a line of points gives the expected neighbours and exact distances.
- **Determinism:** the same seed gives identical arrays. A bulk build equals six uneven incremental batches, and equals one-at-a-time inserts with capacity growth.
- **Exactness only when earned:** when the counters show that every vector was examined (`ef ≥ N`), results equal `FlatIndex` byte for byte. This is checked for L2, IP and cosine at k = 1, 10 and 50. No other test assumes exactness.
- **Duplicates:**
  - ties and natural duplicates follow Flat's order;
  - 40 points × 50 copies: every copy is found, reachability is 1.0, and the alias count is exactly 40 × 49;
  - aliases work with custom ids and later inserts.
- **Accuracy:**
  - returned distances equal the float64 reference distances of the returned rows;
  - results are sorted;
  - single and batch queries agree;
  - recall rises with `ef` to ≥ 0.99;
  - correct at a 10⁴ coordinate offset;
  - cosine is scale invariant and zero vectors are rejected.
- **Robustness:**
  - concurrent searches equal sequential ones;
  - the visited epoch wraps around safely;
  - `k > n` pads with −1 / inf;
  - empty and single-vector indexes work;
  - invalid parameters and inputs are rejected.
- **Benchmarks:** every SIFT 100K graph built in Experiments A–D has 100% of layer 0 reachable from the entry point.

## Results
- **Setup:**
  - 1 thread, plugged in, k = 10, 1,000 **development** queries (SIFT queries 0–999; synthetic held-out split).
  - Each job runs in its own process.
  - QPS is the median of 3 batch runs; latency is 200 single queries.
- **Sources:**
  - `results/hnsw_comparison/20261231-152456-4f98f8/`
  - `results/hnsw_build_sweep/20261231-153109-1265e0/`
  - `results/hnsw_recall100/20261231-153523-e5e3f3/`
- Each run's `plots/` folder holds the figures and `summary.md` the matched-recall tables.
- **Evaluation status:** these are tuning results. Configurations were chosen on the queries reported here. The held-out `test` split (SIFT queries 5000–9999) has not been touched; Module 4 evaluates the chosen settings on it once.
- **Run-to-run variation:** speed-ups compare rows of the same run. Across runs, identical jobs vary by about ±10% (Flat measured 547, 587 and 663 QPS in the three runs; HNSW M 16 / ef 64 measured 5,444 and 5,659 QPS). Recall and distance counts are identical across runs, because the graph is deterministic.

### A. Flat vs IVF vs HNSW, SIFT 100K (`hnsw_comparison`)
| Index | Setting | R@1 | R@10 | QPS | vs Flat | p50 ms | p99 ms | Distances/query |
|---|---|---|---|---|---|---|---|---|
| Flat (certified exact) | — | 1.000 | 1.000 | 547 | 1.0× | 5.14 | 8.34 | 100,026 |
| IVF nlist 1024 | nprobe 32 | 0.979 | 0.967 | 4,513 | 8.2× | 0.61 | 1.05 | 4,649 |
| IVF nlist 1024 | nprobe 64 | 0.998 | 0.991 | 2,690 | 4.9× | 0.77 | 1.43 | 8,050 |
| HNSW M 16, efc 200 | ef 32 | 0.976 | 0.954 | 9,456 | 17.3× | 0.16 | 0.30 | 654 |
| HNSW M 16, efc 200 | ef 64 | 0.995 | 0.988 | 5,444 | 10.0× | 0.25 | 0.39 | 1,084 |
| HNSW M 16, efc 200 | ef 128 | 0.999 | 0.998 | 3,026 | 5.5× | 0.41 | 0.59 | 1,836 |
| HNSW M 16, efc 200 | ef 256 | 1.000 | 1.000 | 1,651 | 3.0× | 0.68 | 0.93 | 3,108 |

- **At matched recall:** HNSW is faster than IVF by 2.1× at the fastest setting reaching 0.95, and by 1.1× at ≥ 0.99 (HNSW reaches 0.998 where IVF reaches 0.991).
- **Distances:** HNSW computes 4–7× fewer distances, but each costs more. They are random-access float32 rows, against IVF's contiguous lists, which are screened in a compiled loop.
- **Single-query latency:** IVF's p50 stays near 0.45–0.6 ms even with few candidates (siftsmall, nprobe 8), so a fixed per-query cost dominates it at low nprobe (centroid scoring of 1,024 centroids plus Python overhead). That cost was not optimised: Module 2 is closed.
- **Build and memory:**

  | | Build | Index bytes per vector |
  |---|---|---|
  | Flat | — | 524 |
  | IVF | 21.1 s (K-Means plus assignment) | 547 |
  | HNSW | 37.3 s | 678 |

  The HNSW graph is 15.4 MB, or 154 B per vector, which is 30% of the raw vectors.

### B. Five datasets (`hnsw_comparison`, fastest measured setting per target)
| Data (100K × 128 unless noted) | Flat QPS | IVF: R@10 ≥ 0.95 | IVF: ≥ 0.99 | HNSW: ≥ 0.95 | HNSW: ≥ 0.99 |
|---|---|---|---|---|---|
| SIFT10K (100 queries) | 4,640 | 0.973, 12,525 (2.7×) | 0.993, 10,456 (2.3×) | 0.967, 30,459 (6.6×) | 0.995, 11,928 (2.6×) |
| SIFT 100K | 547 | 0.967, 4,513 (8.2×) | 0.991, 2,690 (4.9×) | 0.954, 9,456 (17.3×) | 0.998, 3,026 (5.5×) |
| Synthetic clustered, L2 | 673 | 0.997, 7,743 (11.5×) | same | 0.971, 5,431 (8.1×) | 0.997, 3,328 (4.9×) |
| Synthetic clustered, cosine | 739 | 0.996, 7,927 (10.7×) | same | 0.970, 4,596 (6.2×) | 0.996, 2,746 (3.7×) |
| Synthetic uniform | 683 | not reached (max 0.553) | not reached | not reached (max 0.824) | not reached |

**Poor cases, reported as measured:**
- **Synthetic clustered data: IVF beats HNSW at every target** (1.4× at 0.95, 2.3× at 0.99).
  - The graph also has 145 nodes (0.14%) with no incoming layer-0 link, which are unreachable (128 for cosine).
  - *Assumption, not tested:* each blob is isotropic 128-d Gaussian noise around a centre. IVF only has to find the right blob, which its centroids do almost perfectly (R@10 0.997 at nprobe 16). The graph instead has to navigate within a blob, which locally looks like high-dimensional uniform data.
- **Uniform 128-d data defeats both indexes.**
  - At ef 512, HNSW reaches 0.824 but runs at 500 QPS, *slower than Flat* (683). It examined 11,922 vectors per query (12% of N), and a graph step costs roughly 10× more per distance than Flat's BLAS scan.
  - IVF reaches 0.553 at nprobe 128.
  - At comparable recall HNSW is still ahead of IVF (0.50 at 1,801 QPS vs 0.553 at 1,318). Neither is useful: without structure, the nearest neighbours are barely nearer than random points.
- **SIFT10K** has only 100 queries, so one query is 0.01 of recall@1; its figures are noisy.

### C. Build parameters, SIFT 100K (`hnsw_build_sweep`; M varies at efc 200, efc varies at M 16)
| Build | Build time | Build distances | Bytes/vector | Mean / min layer-0 degree | R@10 at ef 32 / 64 / 128 | Fastest ≥ 0.95 | Fastest ≥ 0.99 |
|---|---|---|---|---|---|---|---|
| M 8, efc 200 | 28.6 s | 169 M | 614 | 11.8 / 1 | 0.891 / 0.960 / 0.988 | ef 64, 7,620 QPS | ef 256, 2,144 QPS |
| M 16, efc 200 | 36.5 s | 250 M | 678 | 19.8 / 1 | 0.954 / 0.988 / 0.998 | ef 32, 10,217 QPS | ef 128, 3,146 QPS |
| M 32, efc 200 | 39.0 s | 289 M | 805 | 25.3 / 2 | 0.972 / 0.993 / 0.999 | ef 32, 8,188 QPS | **ef 64, 4,733 QPS** |
| M 16, efc 64 | 12.2 s | 97 M | 678 | 16.0 / 1 | 0.932 / 0.978 / 0.992 | ef 64, 6,422 QPS | ef 128, 3,511 QPS |
| M 16, efc 400 | 65.7 s | 409 M | 678 | 20.8 / 3 | 0.955 / 0.990 / 0.998 | ef 32, 9,770 QPS | ef 128, 3,053 QPS |

Flat in this run: 663 QPS.
- **M:**
  - M 8 needs a larger `ef` for the same recall.
  - M 32 is the fastest way to reach 0.99 (7.1× Flat), at the cost of +127 B per vector against M 16 and a slightly longer build.
  - At ≥ 0.95, M 16 is fastest: lower degree means cheaper hops.
- **ef_construction:**
  - 400 instead of 200 costs 1.8× the build time and improves R@10 by at most 0.002 (within noise for QPS).
  - 64 builds 3× faster and loses about 0.01 recall at ef 64. It also caps recall at **0.998 even at ef 512**: 3 nodes ended up with no incoming link (unreachable), against 0 for the larger builds.
  - Memory does not depend on `ef_construction`: the graph's capacity is fixed by M.
- **Chosen development configuration:** M 16, efc 200, ef 32–128 depending on the target. M 32 / ef 64 when 0.99 must be reached at the highest QPS and memory is not a concern.

### D. Recall@100, SIFT 100K (`hnsw_recall100`; searched at k = 100)
| Index | Setting | R@10 | R@100 | QPS | vs Flat | p50 ms | Distances/query |
|---|---|---|---|---|---|---|---|
| Flat | — | 1.000 | 1.000 | 587 | 1.0× | 4.27 | 100,125 |
| IVF nlist 1024 | nprobe 64 | 0.991 | 0.973 | 1,874 | 3.2× | 0.80 | 8,140 |
| IVF nlist 1024 | nprobe 128 | 0.999 | 0.997 | 1,204 | 2.1× | 1.12 | 14,675 |
| HNSW M 16 | ef 100 | 0.996 | 0.968 | 3,633 | 6.2× | 0.35 | 1,520 |
| HNSW M 16 | ef 200 | 0.999 | 0.994 | 2,098 | 3.6× | 0.55 | 2,579 |
| HNSW M 16 | ef 400 | 1.000 | 0.9996 | 1,155 | 2.0× | 0.94 | 4,333 |

- **At R@100 ≥ 0.99:** HNSW ef 200 runs at 1.7× IVF nprobe 128 (2,098 vs 1,204 QPS).
- **At R@100 ≥ 0.9995:** HNSW ef 400 (0.9996) runs at 1.6× IVF nprobe 256 (0.9999, 719 QPS).
- With k = 100 the result list must hold at least 100 entries, so the cheapest HNSW setting is already ef = 100.

## Graph structure
- **Layer sizes** follow the exponential law: for M = 16, 100,000 / 6,227 / 402 / 32 / 2 nodes.
- **Layer-0 out-degree** (`hnsw_graph.png`):
  - SIFT mean 19.8, out of a limit of 32;
  - on uniform data 20% of nodes sit at the limit (mean 22.5), against a few percent on SIFT.
- **Reachability from the entry point** (breadth-first search over layer 0):

  | Data | Reachable |
  |---|---|
  | SIFT (every build except efc 64) | 100% |
  | SIFT, efc 64 | 99.997% |
  | Synthetic clustered | 99.86% |
  | Synthetic uniform | 99.98% |

  In every build the number of unreachable nodes equals the number of nodes with no incoming layer-0 link. The heuristic and pruning can drop a node from all of its neighbours' lists, which is standard HNSW behaviour and was not "repaired".
- **Build cost:** 2,500 distances per insert on SIFT at M 16 / efc 200, and 9,300 on uniform data (76 s).

## Known limitations
- **Approximate:** HNSW has no recall guarantee. A neighbour the search never reaches is missed, and the float64 re-rank only orders what was found. A small share of nodes (0–0.14% here) can be unreachable from the entry point.
- **Development results only:** all figures above were used for tuning; the final held-out evaluation is Module 4's.
- **Single-threaded construction:** 37 s for 100K SIFT vectors. A global lock serialises searches and inserts on one index (they share the visited array), so concurrent queries on one index do not run in parallel.
- **Memory:** 154 B per vector of graph at M 16, on top of the vectors (2.5× IVF's overhead). There is no deletion or compaction, and no persistence yet (Module 5).
- **Aliases** cover only bit-identical vectors whose earlier copy is found by the insertion search. Near-duplicates are ordinary nodes.
- **Single-query overhead:** `as_matrix` validation costs about 30 µs per call, a large part of HNSW's 0.1–0.2 ms p50 at low `ef`.
- **Not run:** SIFT 500K / 1M (by plan), multithreaded search and real embedding data (Modules 4 and 6).
