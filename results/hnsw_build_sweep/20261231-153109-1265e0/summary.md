| Data | Index | Target R@10 | Fastest measured setting | R@10 | QPS | Speed-up vs Flat | p50 ms | Distances/query |
|---|---|---|---|---|---|---|---|---|
| sift-n100000 (l2) | hnsw | 0.90 | HNSW M=32 efc=200, ef_search=16 | 0.909 | 13932 | 21.0x | 0.14 | 525 |
| sift-n100000 (l2) | hnsw | 0.95 | HNSW M=16 efc=200, ef_search=32 | 0.954 | 10217 | 15.4x | 0.16 | 654 |
| sift-n100000 (l2) | hnsw | 0.99 | HNSW M=32 efc=200, ef_search=64 | 0.993 | 4733 | 7.1x | 0.28 | 1369 |

Flat QPS: sift-n100000 (l2) 663
