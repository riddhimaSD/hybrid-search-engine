# HANDOFF

_Last updated: 2026-12-14 — milestone 1 (BM25 core)_

## What works (verified)
- From-scratch tokenizer (`analysis.py`), CSR-style inverted index + BM25 (`bm25.py`), deterministic top-k (`ranking.py`), JSONL corpus loader with ID validation (`corpus.py`).
- `pytest tests/test_bm25.py` → 11 passed on Windows 11 / Python 3.13 (hand-calculated BM25 fixture, empty inputs, deterministic ties, save/reload, tamper detection).

## Unfinished
- Dense retrieval (exact + ScaNN), RRF fusion, LambdaMART reranker, CLI, SciFact benchmark, demo, CI, README.

## Environment notes
- Dev machine: Windows 11, AMD Ryzen 7 7840HS (8C/16T), 15.2 GB RAM, Python 3.13.
- No WSL2 or Docker installed. ScaNN publishes Linux-only wheels, so ScaNN code paths will be run on a Linux GitHub Actions runner.

## Last commands run
```
python -m pip install -e .
python -m pytest tests/test_bm25.py      # 11 passed
ruff check src tests
```

## Failing tests / benchmark gaps
- None failing. No benchmark run yet.

## Exact next step
Implement `dense.py` (pinned MiniLM encoder, exact dense index, ScaNN index with manifest compatibility checks) and its offline tests.
