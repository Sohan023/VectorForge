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

## Module 2: IVF

### K-Means++ and Lloyd (`vectorforge/kmeans.py`)
- **Seeding:** K-Means++ (D² sampling).
  - Points that coincide with a chosen centre have cost 0 and are never drawn again, so duplicate data does not produce duplicate centroids.
  - If every cost is 0 (fewer distinct points than clusters), the extra clusters stay empty, and this is reported.
- **Centring for L2.** Distances are computed on `x − mean`.
  - L2 distances are unchanged, but the float32 expansion `||x||² − 2x·c + ||c||²` then works with small norms, the Module 1 cancellation lesson.
  - Test: clustering data shifted by 10⁵ gives the same labels as the unshifted data.
- **Assignment:** one BLAS GEMM per chunk, with the `(rows, k)` block capped by `max_chunk_bytes`. The full N × k matrix is never built.
- **Inertia:** recomputed directly from differences in float64, so the reported objective carries no expansion error.
- **Means:** summed in float64.
- **Empty clusters:** each takes the point farthest from its centroid, drawn from a cluster with ≥ 2 points.
  - That point's cost drops to 0, so inertia cannot increase.
  - Tests check that inertia is non-increasing to a relative tolerance of 1e-6; float32 assignment can mis-rank by rounding.
- **Convergence:** stop when the relative inertia improvement is ≤ `tol` (default 1e-4), or after `max_iter` iterations (default 25).
- **Spherical K-Means (cosine):** works on unit vectors, maximises Σ⟨x, c⟩, and uses the normalised mean as the update. A zero mean keeps the previous centroid.
- **Profile-driven change:** the centroid update first used `np.add.at`.
  - Per-dimension weighted `bincount` gives identical sums and is 14× faster: 103 ms vs 1,429 ms per update, SIFT 100K, k = 1024.
  - Training time for 10 iterations at k = 256 fell from 20.4 s to 6.7 s.
  - What remains is the assignment GEMM and the sequential K-Means++ seeding (about 4 ms per centre).
- **Training sample:** a seeded sample of `64 · nlist` vectors by default. FAISS warns below 39 points per centroid.

### Inverted lists: contiguous blocks of the store
- **Layout.** After assignment, `VectorStore.reorder` permutes the rows so each list is one contiguous block. `list_offsets` (nlist + 1 int64) is the whole list structure.
- **Why contiguous.** Screening reads every vector of a probed list. On SIFT 100K (nlist 1024, measured in one session):
  - scattered rows cost 153–166 ns per candidate;
  - contiguous blocks cost 78–100 ns per candidate.
  - That is about 2× faster, because the scan becomes memory-sequential.
- **Rejected alternatives:**
  - a gathered copy per query (`base[rows]`): about 0.47 ms per query at 1,874 candidates;
  - a list-ordered second copy of the data: twice the memory.
- **Cost:** each `add()` re-sorts the labels and moves the rows. That is O(N log N + N·d) per call and briefly needs one extra copy of the vectors, so add in large batches.
- **Ids never change.** The store maps id → row with an int64 array when ids are dense (8 B per vector), never a dict.
- **Ties.** Rows in a list keep insertion order, and an int32 insertion-order array breaks distance ties. This matches Flat's "lowest row" rule exactly.
- **Memory overhead per vector** beyond Flat: 4 B (insertion order) + 8 B (dense id map), plus the centroids stored twice (raw and centred, for scoring).

### Search: approximate only in *which* vectors are examined
- **Steps:**
  1. Centroid scores are computed with the cached `CentroidScorer`, which is centred for L2.
  2. The `nprobe` best lists are taken; ties go to the lowest list.
  3. The candidates go through Flat's certified procedure:
     - float32 screening;
     - the proven error bound;
     - a float64 re-rank using the same `exact_distances` code;
     - the direct float64 fallback.
- **Guarantee:** among the examined vectors the result is exact, and with `nprobe = nlist` IVF returns Flat's result byte for byte. Tests cover every metric, both backends, ties, duplicates, large offsets and the fallback.
- **Fewer than k candidates:** the result is padded with id −1 and distance ∞, never with duplicates or invalid ids.
- **Two backends:**
  - **`numba` (default):** one compiled loop over queries reads the probed row ranges directly and keeps the certified survivors. The float64 re-rank of all survivors is then one batched NumPy call, so final distances and tie order come from exactly Flat's code.
  - **`numpy`:** per-query and readable; kept as the reference.
  - Tests check the two return identical ids and distances.
- **Bound validity:** the float32 dot product is compiled with reassociation and FMA allowed. The Higham bound holds for any summation order, and FMA only reduces the error.
- **Measured** on SIFT 100K, nlist 1024, 200 queries, k = 10, 1 thread, batch QPS, same session:

| nprobe | Recall@10 | NumPy backend | Numba backend |
|---|---|---|---|
| 1 | 0.332 | 4,283 | 22,735 |
| 16 | 0.897 | 1,469 | 6,846 |
| 64 | 0.994 | 407 | 2,600 |
| 1024 (all) | 1.000 (= Flat) | 28 | 230 |

  - Flat ran at 624 QPS in the same session.
- **Single-query latency:** about 0.4–0.9 ms and dominated by fixed NumPy call overhead (10–20 µs per call on this machine).
  - Moving the re-rank into Numba would cut it further, but the final distances would no longer come from Flat's code. That was not worth weakening the guarantee.
- **The error bound needs only the largest stored norm**, which is cached. Scanning all norms per query had cost about 90 µs.

### Metrics
| Metric | Clustering | List selection | Notes |
|---|---|---|---|
| L2 | Euclidean K-Means (centred) | smallest squared L2 to centroid | the reference case |
| cosine | spherical K-Means on normalised vectors | largest cosine | consistent objective, ready for Module 6 |
| IP | Euclidean K-Means on raw vectors | largest inner product | heuristic cells: maximum inner product has no Voronoi cells, so recall per nprobe may be lower |

### Cosine ground truth
- The ground-truth cross-check first compared Flat (normalised float32 vectors) with the reference on the *raw* vectors, and failed on cosine.
- Investigation showed the ids were identical for all 20 × 100 sampled neighbours, and distances differed by at most 1.4e-9, which is normalisation rounding.
- The check runs the reference on the stored representation, which is what Flat guarantees. The audit also changed the direct cosine calculation to half the squared difference of unit vectors, avoiding cancellation close to cosine similarity 1. Ground-truth distances and benchmark scoring use the same float32-normalised representation. Near-identical vectors can still change order when converted from the original inputs; this is the precision limit of the stored representation.

### nlist sensitivity (SIFT 100K, k = 100, 1 thread, plugged in)
- **Training cost** grows roughly linearly in nlist: 1.7 s (256), 21.5 s (1,024), 81.6 s (4,096). K-Means is O(n_train · nlist · d) per iteration, and the sample is 64 · nlist, capped at N.
- **Imbalance** also grows: imbalance factor 1.23 / 1.24 / 1.50, max/mean 3.0 / 4.1 / 6.4.
  - A probed list is on average 1.2–1.5× larger than in a balanced index, which shows up directly as extra candidates per query.
- **Speed-up at matched recall:** more lists cut the candidates needed for a given recall. Recall@10 ≥ 0.99 needed:
  - 13.6K candidates at nlist 256;
  - 7.0K at nlist 1,024;
  - 4.1K at nlist 4,096.
- **Why QPS gains less than candidates:** centroid scoring (4,096 per query) and fixed per-query overhead grow, so the QPS gain is smaller than the candidate reduction.

## Pre-Module 3 audit (31 Dec)

### What was checked
- **Shared code** HNSW reuses: `VectorStore` (growth, the three id-map forms, `reorder`), `Index`, `as_matrix`, the distance conventions, `exact_distances`, the reference, the ground-truth cache and the harness.
- **Certified screening bound against the arithmetic actually used:**
  - L2 counts the error of the cached float32 squared norms, the query norm, the dot product and the three additions; the clip at 0 only reduces error.
  - Cosine adds the float32 normalisation error of stored vectors (each component rounded once, so ‖x‖ ∈ [1 − u, 1 + u]) and the `1 − ⟨q,x⟩` rounding.
  - The re-rank target renormalises in float64, so the gap between `1 − ⟨q,x⟩` and the true cosine distance (≤ (2u + u²)·|cos|) must fit inside the bound. It does: there is a 2u term plus the global 2× margin.
  - The IVF Numba kernel's re-association and FMA keep Higham's bound.
- **Adversarial check, no mismatches:** 7 distributions × 3 metrics × k ∈ {1, 10, 100} × 4 index variants (Flat, Flat with forced fallback, IVF NumPy, IVF Numba at `nprobe = nlist`) all equal the float64 reference exactly in ids and distances.
  - The distributions: Gaussian, 10⁴ offset with 10⁻² spread, integer ties, 100× duplicates, near-identical (10⁻⁶ spread), 10¹⁵ scale and 10⁻²⁰ scale.
  - The largest observed float32 screening error was **3.9% of the certified bound** (IP, near-identical data). The bound is therefore valid and not so loose that it forces fallbacks.
- **K-Means:**
  - K-Means++ is genuine D² sampling: `searchsorted(side="right")` can never pick a zero-cost point.
  - Convergence is tested before the update, so the final labels match the final centroids.
  - The repair keeps inertia monotone, and the spherical update keeps the old direction for a zero mean.
- **Imbalance factor:** checked against the CSV. The formula predicts the first probed list exactly (1.235 predicted vs 1.215 measured at nprobe = 1, SIFT 100K, nlist 1024); the Module 2 note now says so precisely.
- **Benchmark fairness:**
  - Recall is computed correctly: duplicate ids are counted once and padding never counts.
  - Warm-up queries are taken from the end of the query set and timed queries from the start (they overlap only on SIFT10K, where 50 + 100 > 100 queries).
  - Build and search are timed separately; QPS is queries divided by batch wall time (median of 3); one thread is pinned with environment variables plus `threadpoolctl`.
  - The headline IVF figures (9.8× at 0.967 and 5.8× at 0.991) match `results/ivf_nprobe_sweep/.../results.csv`.

### Defects found and fixed
1. **Evaluation integrity: IVF settings were selected on their evaluation queries.** Fixed with dev/test splits (next section); the Module 2 results are now labelled development results.
2. Harness comment said persistence arrives in Module 3; it is Module 5.

Nothing else needed changing. Kept as known limitations:
- `as_matrix` validation costs ~30 µs per call, which dominates single-query overhead for fast indexes.
- `results/flat_baseline/.../config.yaml` records its historical output path (`results/baseline`). It is left untouched because it is a measurement record.

### Evaluation integrity: dev and test queries
- **What is allowed.** Training K-Means or building a graph on the base vectors is legitimate index construction. Choosing parameters on the same queries that report final performance is not.
- **What happened.** Every Module 2 sweep used one query set for both selection and reporting.
- **Data separation, verified:**
  - SIFT queries are never in the SIFT 100K base (0 of 10,000 exact matches) and the base has no duplicate rows.
  - The query file has one natural duplicate pair (queries 2017 and 2688); both are in the dev pool.
  - SIFT10K's 100 queries are exactly SIFT1M queries 0–99.
- **The split** (`load_dataset(..., query_split="dev" | "test")`, `vectorforge.datasets.QUERY_SPLITS`):
  - **SIFT1M and its subsets:**
    - `dev` = queries 0–4999. Every experiment so far used queries 0–999, so all of them are dev.
    - `test` = queries 5000–9999, never used by any experiment. The official ground-truth rows are sliced with the same offset.
  - **SIFT10K:** dev only (its queries are SIFT1M dev queries).
  - **Synthetic data:**
    - `dev` = the existing held-out split, unchanged, so existing caches and results stay valid.
    - `test` = fresh points from the same blobs (or the same cube), drawn from an independent random stream.
  - Dataset keys gain a `-test` suffix, so test ground truth is cached separately.
- **Rule from Module 3 on:** tune on `dev`, report tuning results as such, and evaluate the chosen configurations once on `test` in Module 4.

## Module 3: HNSW

### Graph representation
- **Node ids are store rows.** HNSW never calls `VectorStore.reorder`, so ids stay valid when the store grows and reallocates. External ids are mapped only when results are written.
- **Layer 0:** a dense `(capacity, 2M)` int32 neighbour block plus an int32 degree per node.
- **Upper layers:** only nodes with level ≥ 1 have them (≈ 1/M of the nodes per extra layer: 6.2% for M = 16).
  - A node at level L owns L consecutive rows of a shared `(pool, M)` int32 pool, found through `up_off[node]`.
  - There is no dense adjacency matrix, and no per-node upper-layer capacity.
- **Memory per node:**
  - 8·M + 21 bytes (layer-0 links, degree, level, pool offset, visited mark, two alias fields);
  - plus 4·M + 4 per upper-layer row;
  - for M = 16: 149 B + ~4.5 B, against 512 B for a 128-d float32 vector.
- **Levels:** `floor(-ln U / ln M)`, drawn from a seeded generator in insertion order. Batching the inserts does not change the graph (tested: bulk vs six uneven batches give identical links).

### Construction (paper Algorithm 1, with the Algorithm 4 heuristic)
- **Descent:** greedy descent above the node's level.
- **Search:** on each layer from `min(level, top)` down to 0, a best-first search with `ef_construction` results.
- **Linking:**
  - Choose up to M neighbours with the diversity heuristic: keep a candidate only if it is closer to the new node than to every neighbour already kept; with fewer than M candidates keep them all, as hnswlib does.
  - Add the reverse links.
  - A neighbour over its limit (2M on layer 0, M above) re-selects its links with the same heuristic. Edges can therefore become one-way; that is standard HNSW and is not "repaired".
- **Order of work:** all searches run before any link is made. This is equivalent to the paper's interleaved order, because a layer's links never affect searches on other layers, and it lets duplicates be detected before linking (below).
- **Entry point:** the next layer starts from the closest element found; this is hnswlib's single-entry variant of "ep ← W".

### Exact duplicates are aliases (a deliberate deviation)
- **Failure found while testing:** a test with 50 identical copies of each of 40 points left 19% of the vectors unreachable at *any* `ef_search`, including every copy of one point.
- **Cause:** each neighbour list keeps at most one copy (the others add no direction), so copies lose their incoming links. Copies also fill each other's lists, cutting the group off.
- **Fix:**
  - A new vector whose layer-0 insertion search finds a node at exactly its own float32 self-distance, and which is bit-for-bit equal to that node, becomes an *alias* of it (`alias_of`, `alias_next` chain) instead of a graph node.
  - Search expands aliases during the float64 re-rank, where they share the node's distance and are ordered by row.
  - Result: reachability 1.0, and every copy is returned in Flat's order.
  - Cost: 8 B per node. Real SIFT 100K has no duplicates, so its graph is unaffected.
- **Remaining limitation:** if the earlier copy was itself unreachable when the duplicate arrives, the duplicate becomes an ordinary node.

### Search
- **Layer-0 search:** greedy descent to layer 1, then a best-first search of layer 0 (paper Algorithm 2) with `ef = max(ef_search, k)`:
  - a candidate min-heap and a bounded result max-heap;
  - stop when the nearest unexpanded candidate is farther than the farthest result;
  - visited nodes are marked with a per-search epoch in a reusable `uint32` array (no clearing between searches; cleared only when the epoch would wrap, which is tested).
  - A lock serialises searches and inserts on one index, because they share that array.
- **Final ranking:**
  - Traversal uses float32 distances, with direct differences for L2 so there is no cancellation far from the origin (tested at a 10⁴ offset).
  - The `ef` results are re-ranked with direct float64 distances (the same definitions as `exact_distances`) and ordered by (distance, row).
  - Returned distances are therefore accurate, and ties follow Flat's rule.
- **This does not make HNSW exact.** Only when the counters show that all N vectors were examined (`stats["candidates"] == N`, which happens with `ef ≥ N` on a graph where everything is reachable) does a test require equality with Flat. That case is tested for all metrics.
- **IP:** the same graph, built with `−⟨q,x⟩` as the distance (as hnswlib does). It is not a metric, so the heuristic's geometric reasoning does not strictly apply; results among examined nodes are still exact.

### Optimisation (SIFT 100K, M = 16, ef_construction = 100, 1 thread, plugged in, same session)
| Step | Build | QPS at ef_search = 64 (R@10 0.985) | p50 single query |
|---|---|---|---|
| First correct version | 24.2 s | 4,488 | 0.325 ms |
| Distance loops as vectorised leaf functions | 22.4 s | 4,614 | 0.320 ms |
| Prefetch neighbour rows before computing their distances | 20.5 s | 5,725 | 0.270 ms |
| Id mapping, padding and counter sums inside the kernel | 20.9 s | 5,316 | 0.259 ms |

- **Run-to-run noise:** about ±7% on QPS (identical code measured 5,725 and 5,338), so only the prefetch step is clearly above noise for search.
- **Vectorisation:** a distance written as one function containing both the metric branch and the loop, called from another function, was not inlined and not vectorised: 35 ns per 128-d distance, against 12–14 ns for separate fast-math leaf loops behind an IR-inlined dispatcher (microbenchmark, rows in cache). Search barely gained, because at 100K vectors (51 MB, larger than L3) a random row costs ~100 ns to fetch.
- **Prefetch:** that memory latency is what software prefetch hides. Numba has no prefetch, so a small `@intrinsic` emits `llvm.prefetch` for every cache line of each unvisited neighbour before any of their distances is computed.
  - It helped search by 24% and build by 8%.
  - Prefetching in the pruning step gave nothing measurable and was removed.
- **Single-query wrapper:** moving id mapping and padding into the kernel cut the wrapper from 86 to 43 µs per call.
- **Not optimised:**
  - `as_matrix` input validation (~30 µs per call, shared Module 1 code);
  - re-computing distances when pruning a full neighbour list (hnswlib does the same);
  - multithreaded construction (Module 5 territory).

### What the experiments showed (development queries; tables in [modules/03-hnsw.md](docs/modules/03-hnsw.md))
- **Fewer distances do not translate one-for-one into speed.** On SIFT 100K, HNSW examines 4–7× fewer vectors than IVF at the same recall but is only 1.1–2.1× faster. A graph step loads rows in random order, while IVF screens contiguous lists. On uniform data HNSW manages about 6 M distances/s against Flat's 68 M/s with BLAS, so at 12% of N examined it is slower than exact search.
- **Data structure decides the winner.** HNSW wins on SIFT; IVF wins on the synthetic clustered sets, where a query's blob is found almost perfectly by the centroids; neither works on uniform 128-d data. Module 4 should report all three rather than a single headline.
- **Out-of-distribution queries are harder for the graph.** In an early unit test, queries drawn from blobs not present in the base gave recall 0.925 where in-distribution queries gave ≥ 0.99 at the same `ef`. Test and benchmark queries are drawn from the base distribution; the Module 6 application should hold out queries the same way.
- **`ef_construction` saturates early.** 200 → 400 doubles build time for ≤ 0.002 recall. Too small (64) leaves a few nodes without incoming links, which caps recall below 1.0.
