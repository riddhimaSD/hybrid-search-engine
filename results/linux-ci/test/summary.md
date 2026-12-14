Split: **test** (300 queries), corpus: 5183 docs, warm-up: 20 (val split).  
Hardware: AMD EPYC 9V45 96-Core Processor (2 logical CPUs, 7.7 GB RAM), Linux-7.0.0-1020-azure-x86_64-with-glibc2.43, Python 3.13.18, torch threads 1.

| System | nDCG@10 | Recall@10 | p50 ms | p95 ms | Δ nDCG vs BM25 (95% CI) |
|---|---:|---:|---:|---:|---|
| bm25 | 0.6638 | 0.7834 | 0.21 | 0.37 | — |
| dense-exact | 0.6451 | 0.7833 | 13.55 | 18.54 | -0.0187 [-0.0556, +0.0190] |
| dense-scann | 0.6167 | 0.7400 | 11.72 | 16.73 | -0.0471 [-0.0894, -0.0048] |
| hybrid-exact | 0.7103 | 0.8410 | 14.42 | 19.92 | +0.0465 [+0.0244, +0.0701] |
| hybrid-scann | 0.6987 | 0.8443 | 12.42 | 17.42 | +0.0349 [+0.0112, +0.0601] |
| rerank-exact | 0.7411 | 0.8766 | 15.75 | 21.37 | +0.0774 [+0.0532, +0.1032] |
| rerank-scann | 0.7389 | 0.8816 | 13.40 | 18.44 | +0.0751 [+0.0499, +0.1016] |

ANN neighbour recall vs exact (same query vectors): @10 = 0.9323, @100 = 0.8867; vector-search-only p50: exact 0.126 ms, ScaNN 0.070 ms.
