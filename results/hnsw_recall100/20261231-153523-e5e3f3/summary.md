| Data | Index | Target R@10 | Fastest measured setting | R@10 | QPS | Speed-up vs Flat | p50 ms | Distances/query |
|---|---|---|---|---|---|---|---|---|
| sift-n100000 (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=32 | 0.967 | 2584 | 4.4x | 0.65 | 4739 |
| sift-n100000 (l2) | ivf | 0.95 | IVF nlist=1024, nprobe=32 | 0.967 | 2584 | 4.4x | 0.65 | 4739 |
| sift-n100000 (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=64 | 0.991 | 1874 | 3.2x | 0.80 | 8140 |
| sift-n100000 (l2) | hnsw | 0.90 | HNSW M=16 efc=200, ef_search=100 | 0.996 | 3633 | 6.2x | 0.35 | 1520 |
| sift-n100000 (l2) | hnsw | 0.95 | HNSW M=16 efc=200, ef_search=100 | 0.996 | 3633 | 6.2x | 0.35 | 1520 |
| sift-n100000 (l2) | hnsw | 0.99 | HNSW M=16 efc=200, ef_search=100 | 0.996 | 3633 | 6.2x | 0.35 | 1520 |

| Data | Index | Target R@100 | Fastest measured setting | R@100 | QPS | Speed-up vs Flat | p50 ms | Distances/query |
|---|---|---|---|---|---|---|---|---|
| sift-n100000 (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=32 | 0.908 | 2584 | 4.4x | 0.65 | 4739 |
| sift-n100000 (l2) | ivf | 0.95 | IVF nlist=1024, nprobe=64 | 0.973 | 1874 | 3.2x | 0.80 | 8140 |
| sift-n100000 (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=128 | 0.997 | 1204 | 2.1x | 1.12 | 14675 |
| sift-n100000 (l2) | hnsw | 0.90 | HNSW M=16 efc=200, ef_search=100 | 0.968 | 3633 | 6.2x | 0.35 | 1520 |
| sift-n100000 (l2) | hnsw | 0.95 | HNSW M=16 efc=200, ef_search=100 | 0.968 | 3633 | 6.2x | 0.35 | 1520 |
| sift-n100000 (l2) | hnsw | 0.99 | HNSW M=16 efc=200, ef_search=200 | 0.994 | 2098 | 3.6x | 0.55 | 2579 |

Flat QPS: sift-n100000 (l2) 587
