| Data | Index | Target R@10 | Fastest measured setting | R@10 | QPS | Speed-up vs Flat | p50 ms | Distances/query |
|---|---|---|---|---|---|---|---|---|
| siftsmall (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=16 | 0.914 | 13113 | 2.8x | 0.44 | 1286 |
| siftsmall (l2) | ivf | 0.95 | IVF nlist=1024, nprobe=32 | 0.973 | 12525 | 2.7x | 0.45 | 1499 |
| siftsmall (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=64 | 0.993 | 10456 | 2.3x | 0.45 | 1904 |
| siftsmall (l2) | hnsw | 0.90 | HNSW M=16 efc=200, ef_search=16 | 0.967 | 30459 | 6.6x | 0.09 | 283 |
| siftsmall (l2) | hnsw | 0.95 | HNSW M=16 efc=200, ef_search=16 | 0.967 | 30459 | 6.6x | 0.09 | 283 |
| siftsmall (l2) | hnsw | 0.99 | HNSW M=16 efc=200, ef_search=32 | 0.995 | 11928 | 2.6x | 0.16 | 450 |
| sift-n100000 (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=32 | 0.967 | 4513 | 8.2x | 0.61 | 4649 |
| sift-n100000 (l2) | ivf | 0.95 | IVF nlist=1024, nprobe=32 | 0.967 | 4513 | 8.2x | 0.61 | 4649 |
| sift-n100000 (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=64 | 0.991 | 2690 | 4.9x | 0.77 | 8050 |
| sift-n100000 (l2) | hnsw | 0.90 | HNSW M=16 efc=200, ef_search=32 | 0.954 | 9456 | 17.3x | 0.16 | 654 |
| sift-n100000 (l2) | hnsw | 0.95 | HNSW M=16 efc=200, ef_search=32 | 0.954 | 9456 | 17.3x | 0.16 | 654 |
| sift-n100000 (l2) | hnsw | 0.99 | HNSW M=16 efc=200, ef_search=128 | 0.998 | 3026 | 5.5x | 0.41 | 1836 |
| synthetic-clustered-n100000 (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=16 | 0.997 | 7743 | 11.5x | 0.48 | 2711 |
| synthetic-clustered-n100000 (l2) | ivf | 0.95 | IVF nlist=1024, nprobe=16 | 0.997 | 7743 | 11.5x | 0.48 | 2711 |
| synthetic-clustered-n100000 (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=16 | 0.997 | 7743 | 11.5x | 0.48 | 2711 |
| synthetic-clustered-n100000 (l2) | hnsw | 0.90 | HNSW M=16 efc=200, ef_search=64 | 0.971 | 5431 | 8.1x | 0.24 | 1040 |
| synthetic-clustered-n100000 (l2) | hnsw | 0.95 | HNSW M=16 efc=200, ef_search=64 | 0.971 | 5431 | 8.1x | 0.24 | 1040 |
| synthetic-clustered-n100000 (l2) | hnsw | 0.99 | HNSW M=16 efc=200, ef_search=128 | 0.997 | 3328 | 4.9x | 0.36 | 1421 |
| synthetic-uniform-n100000 (l2) | ivf | 0.90 | not reached | | | | | |
| synthetic-uniform-n100000 (l2) | ivf | 0.95 | not reached | | | | | |
| synthetic-uniform-n100000 (l2) | ivf | 0.99 | not reached | | | | | |
| synthetic-uniform-n100000 (l2) | hnsw | 0.90 | not reached | | | | | |
| synthetic-uniform-n100000 (l2) | hnsw | 0.95 | not reached | | | | | |
| synthetic-uniform-n100000 (l2) | hnsw | 0.99 | not reached | | | | | |
| synthetic-clustered-n100000 (cosine) | ivf | 0.90 | IVF nlist=1024, nprobe=16 | 0.996 | 7927 | 10.7x | 0.54 | 2687 |
| synthetic-clustered-n100000 (cosine) | ivf | 0.95 | IVF nlist=1024, nprobe=16 | 0.996 | 7927 | 10.7x | 0.54 | 2687 |
| synthetic-clustered-n100000 (cosine) | ivf | 0.99 | IVF nlist=1024, nprobe=16 | 0.996 | 7927 | 10.7x | 0.54 | 2687 |
| synthetic-clustered-n100000 (cosine) | hnsw | 0.90 | HNSW M=16 efc=200, ef_search=64 | 0.970 | 4596 | 6.2x | 0.31 | 1031 |
| synthetic-clustered-n100000 (cosine) | hnsw | 0.95 | HNSW M=16 efc=200, ef_search=64 | 0.970 | 4596 | 6.2x | 0.31 | 1031 |
| synthetic-clustered-n100000 (cosine) | hnsw | 0.99 | HNSW M=16 efc=200, ef_search=128 | 0.996 | 2746 | 3.7x | 0.47 | 1412 |

Flat QPS: siftsmall (l2) 4640, sift-n100000 (l2) 547, synthetic-clustered-n100000 (l2) 673, synthetic-uniform-n100000 (l2) 683, synthetic-clustered-n100000 (cosine) 739
