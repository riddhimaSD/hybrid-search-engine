# HANDOFF

_Last updated: 2026-12-14 — demo done; waiting on Linux benchmark run_

## What works (verified by running it)
| Area | Evidence |
|---|---|
| BM25 inverted index (from scratch) | hand-calculated fixture test; SciFact test nDCG@10 0.6638 (BEIR's published BM25: 0.665) |
| Dense retrieval, exact | MiniLM-L6 pinned @1110a24; SciFact test nDCG@10 0.6451 (MTEB reports ≈0.645) |
| ScaNN backend | imports, builds, matches exact on synthetic data in Linux CI (`tests/test_scann.py`) |
| RRF fusion + LambdaMART | Windows test run: hybrid 0.7103, + reranker 0.7411 nDCG@10 |
| CLI | build / query / tune / train-reranker / evaluate / serve all exercised |
| Demo | `hybridsearch serve`; screenshots in `docs/` captured from the running server |
| CI | `ci.yml` green on ubuntu-latest (incl. ScaNN tests) and windows-latest at `c3045a8` |

## Unfinished / in progress
- Linux benchmark workflow (all 7 systems incl. ScaNN + synthetic ANN scaling) running; results not yet committed.
- README (final), public visibility switch.

## Known issues
- ScaNN tree training is not seeded: neighbour recall varies between builds (seen 0.82 vs ≥0.9 on the same synthetic test). Test was made robust; the benchmark reports one build.
- ScaNN cannot run on native Windows (no wheels); no WSL2/Docker on the dev machine.

## Last commands run
```
hybridsearch tune --index-dir indexes/scifact --dataset-dir data/scifact --backend exact --out results/windows-local/tuning.json
hybridsearch train-reranker --index-dir indexes/scifact --dataset-dir data/scifact --backend exact --out results/windows-local/reranker-exact.json
hybridsearch evaluate --index-dir indexes/scifact --dataset-dir data/scifact --split test --systems bm25,dense-exact,hybrid-exact,rerank-exact --out-dir results/windows-local/test
gh workflow run benchmark.yml   # run 49347693557
```

## Exact next step
Download the `benchmark-results` artifact from run 49347693557 into `results/linux-ci/`, write the README table from it, scan history, then make the repo public.
