# VectorForge — Project Plan (seven modules)

**Project:** a vector search engine built from scratch (ACM Student Chapter, IIT Roorkee)
**Deadline:** submit by **19 Jan 2027**; **20 Jan** is an untouched buffer.
**ACM requirement:** an exact nearest-neighbour baseline, at least one ANN algorithm, and experimental results on performance, scalability and limitations.
**Rule:** no FAISS, hnswlib, Annoy, ScaNN, or scikit-learn KMeans/NearestNeighbors for search. General-purpose libraries are fine for infrastructure, tests, plots and embeddings.

## Status (31 Dec, updated after Module 3)
| # | Module | Dates | Status |
|---|---|---|---|
| 1 | Vector Storage and Exact Search | 22–31 Dec | **Complete** |
| 2 | Inverted File Index (IVF) | 31 Dec | **Complete** (ahead of schedule) |
| 3 | Hierarchical Navigable Small World (HNSW) | 31 Dec | **Complete** (ahead of schedule) |
| 4 | Benchmarking and Experimental Analysis | 9–11 Jan | Next |
| 5 | Engine Architecture and Reliability | 12–13 Jan | |
| 6 | API and Real-World Application | 14–16 Jan | |
| 7 | Product Quantization (optional) | only if ahead | |
| — | Report, README, demo video, fresh-clone check | 17–18 Jan | |
| — | Submit / buffer | 19 Jan / 20 Jan | |

**Schedule risk:** Module 1 took nine days instead of three, because of two rounds of numerical-correctness fixes. That leaves no slack before the 20 Jan buffer. The cut order in §6 applies from now.

---

## 1. Module scope

### Module 1 — Vector Storage and Exact Search (complete)
- Contiguous float32 storage with an id ↔ row map; L2 (squared), inner product, cosine; Euclidean helper.
- `FlatIndex`: certified exact search. Float32 BLAS screening with a proven rounding-error bound, then a float64 re-rank. The result equals exhaustive float64 search; there is a direct float64 fallback.
- `vectorforge/reference.py`: an independent direct float64 search, used as the test oracle and to cross-check ground truth.
- Dataset loaders, ground-truth cache and the benchmark harness that later modules reuse.
- Details: [modules/01-vector-storage-and-exact-search.md](modules/01-vector-storage-and-exact-search.md).

### Module 2 — IVF (complete)
- K-Means++ from scratch: seeded, fixed training sample, empty-cluster repair, tolerance that allows equal inertia near convergence; spherical variant for cosine.
- IVF-Flat: each inverted list is a contiguous block of the store's rows (offsets only); `nprobe` search with Flat's certified exact re-rank; Numba screening kernel with a NumPy reference; the same `Index` interface.
- Details: [modules/02-inverted-file-index.md](modules/02-inverted-file-index.md).
- **Tests:** `nprobe = nlist` equals Flat; every vector sits in exactly one list; recall does not decrease as `nprobe` grows; the same seed gives the same centroids.
- **Done when:** a recall–QPS curve against Flat on SIFT10K and SIFT 100K.

### Module 3 — HNSW (complete)
- Compact array graph (dense layer-0 block, shared pool for upper layers), seeded levels, greedy descent, best-first layer-0 search with epoch visited marks, diversity heuristic, degree limits and pruning, incremental insertion; Numba kernels with software prefetch; float64 re-rank of the final candidates; exact duplicates stored as aliases.
- **Tests:** graph invariants (degree limits, no self-loops or duplicate edges, valid ids, layer membership, entry point on the top level), reachability, determinism, batching independence, equality with Flat only when every vector was examined, ties, duplicates, metrics, stress cases.
- Details: [modules/03-hnsw.md](modules/03-hnsw.md).
- **Note:** HNSW search often scales close to logarithmically in practice, but there is no worst-case logarithmic guarantee.

### Module 4 — Benchmarking and Experimental Analysis (9–11 Jan)
- Headline recall–QPS Pareto plot: Flat vs IVF vs HNSW (SIFT 100K/1M, corpus embeddings).
- Scaling with N and with dimension; clustered vs uniform data; parameter sweeps; memory breakdown; QPS at matched recall.
- Flat is the competitive baseline: certified exact, BLAS-backed, run with the same thread count as the ANN indexes.

### Module 5 — Engine Architecture and Reliability (12–13 Jan)
- Versioned persistence (`.npz` + JSON header, checks on load) for every index.
- Profiling, then Numba only where it measurably helps, keeping the NumPy reference implementation.
- Consistent errors and input validation across indexes; optional HNSW tombstone deletes (deleted nodes stay traversable but are never returned; memory is not reclaimed).
- Re-run the headline benchmarks if Module 5 changes performance.

### Module 6 — API and Real-World Application (14–16 Jan)
- Corpus: about 100K Quora questions (or arXiv titles), embedded with sentence-transformers (`all-MiniLM-L6-v2`, 384-d). The model only produces embeddings; all retrieval uses VectorForge.
- 1,000 queries held out before indexing. The model and indexes load once at startup. FastAPI (`/health`, `/search`, `/stats`), and a Streamlit client with an index toggle.
- Embedding time and model load time are reported separately from search latency.

### Module 7 — Product Quantization (optional)
- Only if Modules 1–6 are complete by 16 Jan. PQ codebooks from our own K-Means, ADC lookup tables, IVF-PQ; a memory-vs-recall plot.

---

## 2. Datasets and ground truth
| Purpose | Dataset | Size | Status |
|---|---|---|---|
| Development and correctness | SIFT10K (`siftsmall`) | 10K × 128, 100 queries, L2 | downloaded |
| Main benchmark and scaling | SIFT1M and its subsets | 1M × 128, 10K queries, L2 | downloaded |
| Cosine, real embeddings | App corpus (Module 6) | ~100K × 384, 1K held-out queries | later |
| Dimension and distribution study | Synthetic clustered / uniform | generated | — |

- Official ground truth is used **only** with the full official base set and original ids.
- Any subset or other dataset gets ground truth from `FlatIndex` (equal to exhaustive float64 search on the stored vectors). Cosine ground truth and recall scoring both use the float32-normalised representation. On every computation, 20 sampled queries are re-checked against the direct reference.
- The cache is keyed by a fingerprint of the method version, metric, base and queries.
- Ties are common on SIFT (integer distances), so the harness reports ID-based `recall@k` and tie-aware `recall_tie@k`.
- **Query splits:** `dev` (SIFT queries 0–4999; SIFT10K; synthetic held-out split) for tuning and Modules 2–3; `test` (SIFT queries 5000–9999; fresh synthetic samples) reserved for Module 4's final evaluation of configurations chosen on `dev`.

## 3. Benchmark methodology
- Every index in a comparison uses the same base set, held-out queries, metric and seeds.
- Each job runs in a fresh subprocess with pinned BLAS/Numba threads (1 by default). Multithreaded runs are a separate experiment.
- Build time and query time are separate. Warm-up queries are not timed and do not overlap the timed queries; JIT, model-load and embedding times are reported separately.
- Recorded per row: Recall@1/10/100 (ID and tie-aware), latency mean/P50/P95/P99, QPS, distance computations per query, build time, raw/index/RSS/peak memory, disk size (from Module 5), and the hardware record including power state.
- Build each index once per build setting; sweep `nprobe` / `ef_search` on that same index; compare at matched recall.
- **Integrity:** every reported number comes from a committed CSV produced by a committed config. Run final benchmarks plugged in, because timings on battery vary 2–3×.

## 4. Repository layout
```
vectorforge/   types, distance, storage, base (Index interface), flat, reference, datasets
               + ivf.py, kmeans.py (M2), hnsw.py (M3), persistence.py (M5), pq.py (M7)
benchmarks/    ground_truth, harness, run (CLI), configs/*.yaml, plots.py
app/           build_corpus, api, ui (M6)
tests/         unit/ and integration/
docs/          PLAN.md, modules/NN-*.md, report/ (M4–M6)
results/       <experiment>/<run_id>/{results.csv, hardware.json, config.yaml, plots/, summary.md}
data/          datasets, ground-truth cache, archive (git-ignored)
```

## 5. Engineering standards
- Type hints and input validation at public APIs; typed exceptions; ruff clean.
- Deterministic tests on small data, with no network access in CI.
- One short note per module in `docs/modules/`; decisions and trade-offs in `DESIGN_NOTES.md`.
- No unverified claims: correctness statements must name the precision they hold to.

## 6. Cut order if behind
1. Module 7 (PQ)
2. Numba beyond the single hottest kernel (Module 5)
3. HNSW deletes
4. Streamlit UI (keep FastAPI and a CLI)
5. SIFT1M for HNSW (cap at 100K–500K)
6. Synthetic dimension study (2–3 points)

**Never cut:** Flat, IVF, HNSW, ground-truth correctness, the harness, the headline Pareto plot, the limitations section, tests, README, report, demo video.

## 7. Submission checklist
- [x] Flat, IVF (own K-Means++), HNSW implemented and tested
- [ ] Ground truth independently cross-checked; recall measured both ways
- [ ] Headline Pareto, scaling, parameter and memory results from committed configs
- [ ] Persistence for every index
- [ ] API + application working end to end
- [ ] README, DESIGN_NOTES.md, module notes, report (PDF), demo video link
- [ ] Limitations section; AI-use statement consistent with the ACM rules
- [ ] Fresh-clone check; CI green; submitted by 19 Jan
