# Hybrid Passage Search Engine

A small, fully reproducible hybrid retrieval system built to answer one question honestly:
**when does hybrid search beat lexical or dense search alone, and what does it cost?**

- **BM25 implemented from scratch**: tokenizer, inverted index (postings, document frequencies, document lengths), scoring, deterministic tie-breaking, save/reload. No Lucene, Elasticsearch or BM25 package.
- **Dense retrieval** with a pinned, CPU-only sentence encoder (`all-MiniLM-L6-v2`), an **exact** brute-force searcher as the correctness baseline, and **ScaNN** as the approximate backend.
- **Reciprocal rank fusion (RRF)** of the BM25 and dense candidate lists.
- A **LambdaMART reranker** (LightGBM `lambdarank`) over 8 explainable features, with per-result SHAP explanations.
- A benchmark harness on **BEIR SciFact** with the official relevance labels, strict train/val/test separation, and paired bootstrap confidence intervals.

**Main measured result** (SciFact test, 300 queries, 5,183 abstracts): hybrid BM25 + dense with RRF raises nDCG@10 from **0.664 (BM25)** to **0.710**, and the LambdaMART reranker raises it to **0.741** (+0.077, 95% CI [+0.053, +0.103]). Dense retrieval alone (0.645) is *not* better than BM25 here. The extra cost is query embedding: ~14 ms of the ~16–19 ms per hybrid query on a laptop CPU, against <1 ms for BM25 alone. Over 5k documents, approximate nearest-neighbour search buys nothing measurable; see [ANN: what ScaNN does and doesn't buy here](#ann-what-scann-does-and-doesnt-buy-here).

<!-- LINUX_RESULTS -->

---

## Contents
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Sample query (real output)](#sample-query-real-output)
- [Demo](#demo)
- [Benchmark](#benchmark)
- [One query that improved, one that got worse, one that failed](#one-query-that-improved-one-that-got-worse-one-that-failed)
- [ANN: what ScaNN does and doesn't buy here](#ann-what-scann-does-and-doesnt-buy-here)
- [Tests and CI](#tests-and-ci)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)
- [What I should be able to explain in an interview](#what-i-should-be-able-to-explain-in-an-interview)
- [Attribution and licenses](#attribution-and-licenses)

## Architecture

```mermaid
flowchart LR
  subgraph offline["Offline indexing (hybridsearch build)"]
    C[(corpus.jsonl<br/>stable doc IDs)] --> T[Tokenizer<br/>NFKC, lowercase, stopwords,<br/>S-stemmer]
    T --> II[Inverted index<br/>postings, df, doc lengths<br/>bm25/]
    C --> E[MiniLM-L6-v2 encoder<br/>pinned revision, CPU, batch 64]
    E --> EMB[(embeddings.npy<br/>5183 x 384 float32<br/>dense/)]
    EMB --> SC[ScaNN tree + AH + reorder<br/>scann/ - Linux only]
    II -. doc-ID fingerprint .- EMB
  end

  subgraph online["Online query path (hybridsearch query / serve)"]
    Q[query] --> QT[Tokenizer] --> B[BM25 top-100<br/>k1=1.2, b=0.5]
    Q --> QE[Query encoder<br/>~14 ms on CPU] --> D{Dense top-100}
    D -->|backend=exact| DE[Brute-force dot product]
    D -->|backend=scann| DS[ScaNN search]
    B --> F[RRF fusion<br/>k=3]
    DE --> F
    DS --> F
    F --> R[LambdaMART reranker<br/>8 features, LightGBM]
    R --> OUT[top-k + explanations]
  end

  II --> B
  EMB --> DE
  SC --> DS
```

Every stage is implemented and benchmarked. Two caveats: ScaNN runs only on Linux (benchmarked on a GitHub Actions runner, not on the Windows dev machine), and the reranker is trained on SciFact's train split only.

**Correctness contracts**
- **Deterministic order everywhere:** score descending, then external doc ID ascending. That holds for BM25, exact dense, ScaNN (re-sorted after exact re-scoring), RRF and the reranker.
- **Index compatibility:** BM25, dense and ScaNN artifacts each store a SHA-256 fingerprint of the ordered doc-ID list, plus the tokenizer version or the encoder name@revision. Loading a mismatched pair raises an error instead of returning wrong results.
- **No silent fallback:** if ScaNN isn't importable, `--backend scann` raises `ScannUnavailableError`. Exact results are never labeled as ScaNN. For corpora too small for tree + asymmetric hashing (<1000 docs), ScaNN runs in brute-force mode and the config records `mode: brute_force`.

## Quickstart

Python 3.13. Commands assume the repo root. On Windows, use `.venv\Scripts\` instead of `.venv/bin/`.

```bash
git clone https://github.com/riddhimaSD/hybrid-search-engine.git
cd hybrid-search-engine
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Linux only: CPU torch wheel first (avoids pulling CUDA)
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-test.txt
pip install -r requirements-scann.txt                  # Linux / WSL2 only
pip install -e . --no-deps

pytest                                                 # offline: no model or dataset download
```

**Build, query, benchmark**

```bash
hybridsearch download-scifact --data-dir data          # ~2.7 MB, MD5-verified
hybridsearch build --corpus data/scifact/corpus.jsonl --index-dir indexes/scifact --encoder minilm [--scann]
hybridsearch tune           --index-dir indexes/scifact --dataset-dir data/scifact --out results/tuning.json
hybridsearch train-reranker --index-dir indexes/scifact --dataset-dir data/scifact --out results/reranker.json
hybridsearch query "vitamin D deficiency increases fracture risk" --index-dir indexes/scifact --mode rerank [--backend scann]
hybridsearch evaluate --index-dir indexes/scifact --dataset-dir data/scifact --split test \
    --systems bm25,dense-exact,dense-scann,hybrid-exact,hybrid-scann,rerank-exact,rerank-scann --out-dir results/run
hybridsearch serve --index-dir indexes/scifact          # demo at http://127.0.0.1:8765
```

Modes: `bm25`, `dense`, `hybrid` (BM25 + dense → RRF), `rerank` (hybrid → LambdaMART). Backends: `exact`, `scann`.
The first `build` downloads the model (~90 MB) into the Hugging Face cache. Nothing large is written into the repo: `data/` and `indexes/` are git-ignored.

**ScaNN on Windows:** ScaNN publishes Linux wheels only. Use WSL2 (`wsl --install -d Ubuntu`, then follow the Linux steps inside it), or run the [benchmark workflow](.github/workflows/benchmark.yml), which does the whole pipeline on a clean Ubuntu runner.

## Sample query (real output)

<!-- SAMPLE_QUERY -->

## Demo

`hybridsearch serve` starts a local page with four ranking columns side by side and an inspector. Click any result to see its rank in every mode, its per-term BM25 contributions, its cosine similarity, the RRF arithmetic, and the reranker's SHAP contributions. ▲/▼ badges show movement relative to the previous stage (BM25 → hybrid → rerank). The page has three built-in examples: an exact-keyword query, a paraphrase, and a failure case.

**Paraphrase.** The relevant abstract says *"autoimmunity"* and the query says *"autoimmune"*. The S-stemmer doesn't conflate them, so BM25 ranks the abstract #359. Dense ranks it #1, and fusion and the reranker keep it at #1.

![Demo: paraphrase query](docs/demo-paraphrase.png)

**Exact keyword.** *"Ivermectin is used to treat onchocerciasis."* The relevant abstract is dense rank #508, but `onchocerciasis` (df = 1) gives BM25 rank #1. RRF keeps it at #1.

![Demo: exact keyword query](docs/demo-exact-keyword.png)

<!-- BENCHMARK -->
