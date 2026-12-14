# HANDOFF

_Last updated: 2026-12-14. Full pipeline benchmarked; README written._

## What works (verified by running it)
| Area | Evidence |
|---|---|
| BM25 inverted index (from scratch) | hand-calculated fixture test; SciFact test nDCG@10 0.6638 (BEIR's published BM25: 0.665) |
| Dense retrieval, exact | MiniLM-L6 pinned @1110a24; SciFact test nDCG@10 0.6451 |
| ScaNN backend | Linux CI: unit tests + full benchmark; neighbour recall@10 0.932 vs exact |
| RRF + LambdaMART | test nDCG@10 hybrid 0.7103, reranked 0.7411 (exact); 0.6987 / 0.7389 (ScaNN) |
| Cross-OS determinism | all 300 test top-10 lists identical on Windows and Linux for the 4 exact systems |
| Clean-environment runs | (a) GitHub Actions run 49349984295: fresh Ubuntu, pinned install, tests, download, build, tune, train, query, 7-system benchmark, ANN scaling; (b) fresh clone + new venv on Windows: install, tests, download, build, query |
| Demo | `hybridsearch serve`; screenshots in `docs/` captured from the running server |
| CI | `ci.yml` on ubuntu (with ScaNN) + windows |

## Unfinished / not done
- ScaNN parameters were not tuned (fixed 64 leaves / 16 searched / reorder 200). A leaves-to-search sweep on val queries is the obvious next experiment.
- ScaNN tree training is unseeded; only one build was benchmarked.
- No WSL2 on the dev machine, so ScaNN has never run on the laptop itself.

## Bugs found by the clean runs (fixed)
1. ScaNN asymmetric hashing fails on <16 vectors → brute-force mode for tiny corpora (`e5225ae`).
2. ScaNN index failed to reload from a relative `--index-dir` (assets stored cwd-relative) → relocatable assets + regression test (`0e1576e`).
3. Flaky ScaNN recall test from unseeded training (`7f52c1e`).

## Last commands run
```
gh workflow run benchmark.yml                    # run 49349984295, success
gh run download 49349984295 -n benchmark-results -D results/linux-ci
pytest -q ; ruff check src tests scripts
```

## Exact next step
Run a ScaNN `num_leaves_to_search` sweep on val queries (recall vs latency curve), then re-run the test benchmark once with the chosen setting.
