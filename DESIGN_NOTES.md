# VectorForge: Design Notes

These notes record *why* each decision was made, and the alternatives considered. Each module adds a section.

## Module 1: Foundation

### Storage: one contiguous float32 matrix
- **Chosen:** a pre-allocated `(capacity, d)` array that doubles in size when full.
- **Alternatives:** a list of per-vector arrays (cache-unfriendly, and can't go straight to BLAS); `np.vstack` on every add (O(N) per add, O(N²) in total).
- **Why:** the live region `data[:n]` is a zero-copy, contiguous view, which BLAS, Numba and `np.savez` can all use directly.

### External ids vs rows
- Indexes work with **rows** (dense 0..n-1) internally, because arrays need dense positions.
- Callers see **ids** (any non-negative int64).
- The mapping lives in the store, so ANN indexes never deal with sparse ids.
- **No map while ids equal rows.** That is the default auto-id case. A dict (~100 bytes per vector, counted in `nbytes()`) is built only once a caller supplies other ids.
- **Bulk-add sizing.** A bulk add sizes the arrays exactly. Small appends double the capacity, so appends stay amortised O(1).

### Distance convention
- Every metric is turned into a distance where **smaller means closer**: squared L2, `-<q,x>`, and `1 − cos`.
- Squared L2 ranks vectors exactly like Euclidean distance and needs no square root. `distance.euclidean` gives the Euclidean value itself, and so does `np.sqrt` of a result.
- Inputs are rejected if they contain NaN or infinity, or a squared norm above float32 max / 4. That limit means the L2 expansion can never overflow.
- One top-k routine then serves all metrics.
- Cosine normalises vectors on insert and on query, so cosine *is* inner product, with a single code path. Zero vectors are rejected because cosine is undefined for them.

### Flat search: certified exact
`FlatIndex` returns exactly what an exhaustive float64 search of the stored float32 vectors returns, with ties broken by the lowest row. "Exact" means up to float64 rounding of the direct distances, not beyond.

**How it works**
1. **Screen:** compute every distance in float32 with one GEMM per chunk (`||q||² − 2q·x + ||x||²`).
2. **Bound:** rounding makes those values approximate, but the error is bounded by `E`. For L2, `E ≈ 2·(d·u + 3u)·(‖q‖ + max‖x‖)²`, with `u = 2⁻²⁴` (Higham §3.1); the factor 2 is a safety margin.
3. **Filter:** let `t` be the k-th smallest screened value.
   - The true k-th distance is ≤ `t + E`.
   - A vector screened above `t + 2E` is truly above `t + E`, so it cannot be in the top-k.
   - Every other vector survives, including all vectors tied at rank k.
4. **Re-rank:** recompute the survivors directly in float64 (differences, not the expansion) and sort by (distance, row).

**Fast path and fallback**
- **Fixed pool.** One `argpartition` takes the `k + max(16, k//4)` best screened vectors. If the worst of these is above `t + 2E`, every survivor is inside the pool, and nothing else is scanned. That holds for every query on SIFT and on the synthetic data.
- **Full-row scan.** Otherwise, that query's whole row is scanned for survivors. Examples are many vectors tied at rank k, or large, closely spaced vectors.
- **Fallback.** A query with more than `max_candidates` survivors (default `max(1024, 32k)`) falls back to the direct float64 search. It stays exact but is 6–15× slower (see the table below).
- **Avoiding the fallback.** Large norms with small gaps cause it. Centring the data (subtracting the mean, which does not change L2 distances) avoids it.

**Why this replaced the earlier fast/exact modes**
- The earlier default kept a fixed pool and simply trusted it, so it was not exact. On 5,000 × 32-d Gaussian vectors shifted by a constant, its Recall@10 was 0.840 at shift 1,000 and 0.005 at shift 10,000.
- The separate exact mode was correct but 6–15× slower.
- The certified version is as fast as the old default on real data, and exact on all of it. Tests run shifts up to 10⁶ for every metric, with and without the fallback.

**Measured**
- Setup: 1 thread, best of 3, 200 queries, one session on battery.
- Columns:
  - "old default": the earlier fixed-pool mode, which was not exact.
  - "certified": the current `FlatIndex`.
  - "direct float64": `reference.py`, the old exact mode.

| Data | k | Old default (QPS) | Certified (QPS) | Direct float64 (QPS) |
|---|---|---|---|---|
| SIFT10K | 10 | 4,670 | 4,366 | 355 (k=100) |
| SIFT10K | 100 | 3,073 | 2,260 | 355 |
| SIFT 100K | 10 | 520 | 592 | 35 (k=100) |
| SIFT 100K | 100 | 548 | 541 | 35 |
| Synthetic 100K | 10 | 612 | 603 | 36 (k=100) |
| Synthetic 100K | 100 | 521 | 513 | 36 |

- **SIFT10K, k=100:** the certified version is ~25% slower here. At N = 10K the fixed costs (bound, `take_along_axis`, the second partition of the pool) are not amortised.
- **N = 100K:** the old and new versions are within run-to-run noise.

**Profile-driven choice**
- Measured: SIFT 100K, 200 queries, k = 100, 1 thread.
- `argpartition` with two split points (k and pool) cost 359 ms, against 146 ms for a single split point.
- The search therefore partitions once at the pool size, then finds the k-th value inside the 125-element pool.
- Per-chunk timings:
  - GEMM: 174 ms
  - `argpartition`: 146 ms
  - Re-rank: about 30 ms
- **Assumption:** IEEE-754 float32 arithmetic inside BLAS (true for OpenBLAS and MKL). Ground-truth generation re-checks 20 sampled queries against the direct reference on every computation, so a violation would be caught.

### Search working memory vs process memory
- `max_chunk_bytes` (default 256 MiB) budgets the **temporary arrays of one search chunk**: the distance rows, the int64 `argpartition` output and the re-rank buffers. A test checks the traced peak stays within 1.5× the budget.
- It does **not** cover the stored vectors, the returned results, the dataset or the Python process. Total process memory is therefore higher, and is reported separately as `rss_*` and `peak_rss_*`.
- It is a target, not a hard cap: a chunk always holds at least one query (about 12 bytes per stored vector).

### Benchmark isolation
- Each (dataset, index, build params, threads) job runs in a **fresh subprocess** with `OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS` set.
  - Verified: the child process reports an OpenBLAS pool of 1 thread.
- Why:
  1. peak RSS belongs to that job only;
  2. some BLAS builds read their thread count only at start-up;
  3. a crash in one job does not lose the others.
- Ground truth is computed in the parent process first, so it never counts towards a job's memory.
- Memory fields:
  - `index_bytes`: the index's own arrays;
  - `rss_*`: current values;
  - `peak_rss_*`: process-lifetime peaks, which **include dataset loading**.

### Ground-truth policy
- Official ground truth is attached **only** when the base set is the full official base set.
- Any subset gets recomputed ground truth from `FlatIndex` (equal to exhaustive float64 search), cached per (dataset key, metric, k).
  - Every computation also re-checks 20 seeded queries against `reference.py`, the direct float64 search, and raises on any difference.
  - The new method (`flat-certified-v1`) gave byte-identical ids and distances to the old direct-reference caches on SIFT 100K and synthetic 100K (1,000 queries, k = 100). It took 3.1–3.5 s instead of about 25 s.
- Correctness is checked **by distance**, because equal distances make ID order arbitrary.
- The cache stores a fingerprint of the method version, the base, the queries and the metric, so changed data is never matched to an old file. Writes are atomic.

### Two recall definitions
- `recall@k` is ID-based: |returned ∩ true top-k| / k. This is the standard, strict definition.
- `recall_tie@k` counts a returned vector as a hit if its exact distance is ≤ the true k-th distance. This is the ann-benchmarks idea.
- Each ID counts once per query, however often it is returned, and padding never counts.
- **Why both:** SIFT has integer distances with many exact ties. All 9 top-10 "misses" of exact search on SIFT1M (1,000 queries) were equal-distance substitutes. ID-based recall penalises an index for a tie it cannot see.

### Threads and timing
- Profiling showed that only the BLAS GEMM uses multiple threads (2.1× at 12 threads). Element-wise math and `argpartition` are single-threaded NumPy (64% of the time), which explains the ~1.3× overall gain at 12 threads (Amdahl's law).
  - Why the GEMM itself scales only 2.1× is a hypothesis (memory bandwidth or OpenBLAS's handling of tall-skinny shapes) and has not been profiled.
- Timings on this laptop vary 2–3× with power state (on battery, "Balanced" plan during Module 1). Every run records `power_plugged` and `power_plan`. Compare numbers only within a single run.
