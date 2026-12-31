| Data | Index | Target R@10 | Fastest measured setting | R@10 | QPS | Speed-up vs Flat | p50 ms | Distances/query |
|---|---|---|---|---|---|---|---|---|
| siftsmall (l2) | ivf | 0.90 | IVF nlist=256, nprobe=8 | 0.908 | 12300 | 3.3x | 0.54 | 673 |
| siftsmall (l2) | ivf | 0.95 | IVF nlist=256, nprobe=16 | 0.970 | 10088 | 2.7x | 0.54 | 1043 |
| siftsmall (l2) | ivf | 0.99 | IVF nlist=256, nprobe=32 | 0.998 | 8085 | 2.2x | 0.52 | 1741 |
| sift-n100000 (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=32 | 0.967 | 4877 | 9.8x | 0.54 | 4649 |
| sift-n100000 (l2) | ivf | 0.95 | IVF nlist=1024, nprobe=32 | 0.967 | 4877 | 9.8x | 0.54 | 4649 |
| sift-n100000 (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=64 | 0.991 | 2895 | 5.8x | 0.69 | 8050 |
| synthetic-clustered-n100000 (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=16 | 0.997 | 7585 | 11.4x | 0.46 | 2711 |
| synthetic-clustered-n100000 (l2) | ivf | 0.95 | IVF nlist=1024, nprobe=16 | 0.997 | 7585 | 11.4x | 0.46 | 2711 |
| synthetic-clustered-n100000 (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=16 | 0.997 | 7585 | 11.4x | 0.46 | 2711 |
| synthetic-uniform-n100000 (l2) | ivf | 0.90 | IVF nlist=1024, nprobe=1024 | 1.000 | 194 | 0.3x | 5.68 | 101034 |
| synthetic-uniform-n100000 (l2) | ivf | 0.95 | IVF nlist=1024, nprobe=1024 | 1.000 | 194 | 0.3x | 5.68 | 101034 |
| synthetic-uniform-n100000 (l2) | ivf | 0.99 | IVF nlist=1024, nprobe=1024 | 1.000 | 194 | 0.3x | 5.68 | 101034 |
| synthetic-clustered-n100000 (cosine) | ivf | 0.90 | IVF nlist=256, nprobe=4 | 0.981 | 7621 | 11.1x | 0.52 | 2068 |
| synthetic-clustered-n100000 (cosine) | ivf | 0.95 | IVF nlist=256, nprobe=4 | 0.981 | 7621 | 11.1x | 0.52 | 2068 |
| synthetic-clustered-n100000 (cosine) | ivf | 0.99 | IVF nlist=1024, nprobe=16 | 0.996 | 7163 | 10.4x | 0.53 | 2687 |

Flat QPS: siftsmall (l2) 3676, sift-n100000 (l2) 498, synthetic-clustered-n100000 (l2) 665, synthetic-uniform-n100000 (l2) 666, synthetic-clustered-n100000 (cosine) 686
