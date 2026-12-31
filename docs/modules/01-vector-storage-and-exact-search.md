# Module 1: Vector Storage and Exact Search (22–31 Dec)

## What was built
| File | Purpose |
|---|---|
| `vectorforge/types.py` | Metrics, result type, exceptions, input validation (NaN/inf, overflow-safe magnitudes) |
| `vectorforge/distance.py` | Squared L2, inner product, cosine ("smaller is closer"); Euclidean helper; direct float64 distances |
| `vectorforge/storage.py` | Growable float32 matrix and cached norms; id ↔ row map only when ids differ from rows |
| `vectorforge/base.py` | The `Index` interface shared by every index |
| `vectorforge/flat.py` | Certified exact brute-force search: float32 BLAS screening, error bound, float64 re-rank |
| `vectorforge/reference.py` | Independent direct float64 exhaustive search: test oracle and ground-truth cross-check |
| `vectorforge/datasets.py` | SIFT loaders, subsets, synthetic data, held-out queries |
| `benchmarks/` | Ground-truth cache, measurement harness, YAML-driven runner |

The reasoning behind each choice is in [DESIGN_NOTES.md](../../DESIGN_NOTES.md).

## Requirements
| Requirement | Where | Status |
|---|---|---|
| Store high-dimensional vectors | `storage.py` | Done |
| Euclidean distance | squared L2 in search (same ranking); `distance.euclidean` for the value | Done |
| Exact NN search from scratch | `FlatIndex`, `reference.py` | Done, equal to exhaustive float64 |
| Reliable baseline for ANN | `FlatIndex` + ground-truth policy | Done |
| Cosine / inner product | `Metric.COSINE`, `Metric.IP` | Done |
| Vectorised distances, efficient top-k | GEMM screening, `argpartition` | Done |
| Independent exhaustive ground truth | `reference.py`, sampled cross-check | Done |
| Numerical stability | error-bound filter, float64 re-rank, overflow guard | Done |
| Batched queries | `batch_search`, memory-bounded chunks | Done |

## Verified
- The direct reference reproduces the official SIFT10K top-100 distances exactly.
- `FlatIndex` equals the direct reference on every query in these checks:
  - **Large-norm stress grid:** offsets up to 10⁶, scales 10⁻³ to 10³, every metric, k ∈ {1, 10, N, > N}.
  - **SIFT10K:** 100 queries.
  - **SIFT 100K and synthetic 100K:** 200 queries each.
- Ground truth from the new method is byte-identical to the previous direct-reference caches: SIFT 100K and synthetic 100K, 1,000 queries, k = 100.
- All 9 top-10 mismatches against the official SIFT1M ground truth (1,000 queries) were ties at the same distance. This was measured with the earlier code.

## Baseline
Source: `results/flat_baseline/20261231-000935-cc1ecc/`.
- Hardware: Ryzen 5 5600H, **on battery, "Balanced" power plan**.
- Recall is 1.000 at k = 1, 10 and 100 (ID-based and tie-aware).
- Latency is for single queries.

| Dataset | N | Threads | QPS (batch) | p50 | p99 |
|---|---|---|---|---|---|
| SIFT10K | 10K | 1 | 2,061 | 0.90 ms | 1.46 ms |
| SIFT10K | 10K | 12 | 2,236 | 1.05 ms | 1.48 ms |
| Synthetic clustered, 128-d | 100K | 1 | 456 | 6.05 ms | 8.86 ms |
| Synthetic clustered, 128-d | 100K | 12 | 607 | 3.89 ms | 5.42 ms |

- **Comparing with 24 Dec:** these figures are lower than the 24 Dec run (old fixed-pool code: 2,839 and 530 QPS at 1 thread; archived in `data/archive/baseline-2026-12-24-fast-mode/`).
- **Why the comparison is not like-for-like:** the two runs are from different sessions. A same-session, interleaved comparison (DESIGN_NOTES.md) puts the certified version level with the old code at N = 100K, and about 25% slower at SIFT10K with k = 100.

## Known limits
- **Exactness is up to float64 rounding** of the direct distances on the stored float32 vectors. It assumes IEEE float32 arithmetic in BLAS, which is checked by the sampled cross-check.
- **Large norms with small gaps trigger the direct fallback.** The fallback is 6–15× slower per affected query (measured: direct float64 vs certified), but still exact. Centring the data avoids it.
- **Timings vary 2–3× between sessions** on this laptop. Compare numbers within one run only, and run final benchmarks plugged in.
- **`max_chunk_bytes` limits search working memory, not total process memory.**
- **SIFT1M has no current baseline.** Rerun `benchmarks/configs/flat_sift1m.yaml` in Module 4.
- **What `ndis` counts:** N screened distances per query, plus every float64 re-rank. That is usually N + k + max(16, k//4).
- **Empty fields:** `disk_bytes` and `jit_s` stay empty until persistence and Numba are added (Module 5).
