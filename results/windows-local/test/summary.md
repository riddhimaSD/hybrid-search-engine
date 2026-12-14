Split: **test** (300 queries), corpus: 5183 docs, warm-up: 20 (val split).  
Hardware: AMD Ryzen 7 7840HS w/ Radeon 780M Graphics (16 logical CPUs, 15.2 GB RAM), Windows-11-10.0.26300-SP0, Python 3.13.2, torch threads 8.

| System | nDCG@10 | Recall@10 | p50 ms | p95 ms | Δ nDCG vs BM25 (95% CI) |
|---|---:|---:|---:|---:|---|
| bm25 | 0.6638 | 0.7834 | 0.60 | 1.17 | — |
| dense-exact | 0.6451 | 0.7833 | 14.74 | 20.24 | -0.0187 [-0.0556, +0.0190] |
| hybrid-exact | 0.7103 | 0.8410 | 16.21 | 20.57 | +0.0465 [+0.0244, +0.0701] |
| rerank-exact | 0.7411 | 0.8766 | 18.51 | 23.98 | +0.0774 [+0.0532, +0.1032] |
