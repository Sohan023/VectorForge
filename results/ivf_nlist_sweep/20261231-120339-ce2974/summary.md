| Data | Index | Target R@10 | Fastest measured setting | R@10 | QPS | Speed-up vs Flat | p50 ms | Distances/query |
|---|---|---|---|---|---|---|---|---|
| sift-n100000 (l2) | ivf | 0.90 | IVF nlist=4096, nprobe=32 | 0.902 | 2846 | 5.0x | 0.70 | 5306 |
| sift-n100000 (l2) | ivf | 0.95 | IVF nlist=4096, nprobe=64 | 0.964 | 2283 | 4.0x | 0.61 | 6340 |
| sift-n100000 (l2) | ivf | 0.99 | IVF nlist=4096, nprobe=128 | 0.991 | 1557 | 2.7x | 1.15 | 8301 |

| Data | Index | Target R@100 | Fastest measured setting | R@100 | QPS | Speed-up vs Flat | p50 ms | Distances/query |
|---|---|---|---|---|---|---|---|---|
| sift-n100000 (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=32 | 0.908 | 2061 | 3.6x | 0.87 | 4739 |
| sift-n100000 (l2) | ivf | 0.95 | IVF nlist=4096, nprobe=128 | 0.964 | 1557 | 2.7x | 1.15 | 8301 |
| sift-n100000 (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=128 | 0.997 | 1100 | 1.9x | 1.29 | 14675 |

Flat QPS: sift-n100000 (l2) 571
