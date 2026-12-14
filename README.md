# Hybrid Passage Search Engine

A small, fully reproducible hybrid retrieval system built to answer one question honestly:
**when does hybrid search beat lexical or dense search alone, and what does it cost?**

- **BM25 implemented from scratch**: tokenizer, inverted index (postings, document frequencies, document lengths), scoring, deterministic tie-breaking, save/reload. No Lucene, Elasticsearch or BM25 package.
- **Dense retrieval** with a pinned, CPU-only sentence encoder (`all-MiniLM-L6-v2`), an **exact** brute-force searcher as the correctness baseline, and **ScaNN** as the approximate backend.
- **Reciprocal rank fusion (RRF)** of the BM25 and dense candidate lists.
- A **LambdaMART reranker** (LightGBM `lambdarank`) over 8 explainable features, with per-result SHAP explanations.
- A benchmark harness on **BEIR SciFact** with the official relevance labels, strict train/val/test separation, and paired bootstrap confidence intervals.

**Main measured result** (SciFact test, 300 queries, 5,183 abstracts): hybrid BM25 + dense with RRF raises nDCG@10 from **0.664 (BM25)** to **0.710**, and the LambdaMART reranker raises it to **0.741** (+0.077, 95% CI [+0.053, +0.103]). Those figures use the exact dense backend; with ScaNN they are 0.699 and 0.739. Dense retrieval alone (0.645) is *not* better than BM25 here. The extra cost is query embedding: ~14 ms of the ~16–19 ms per hybrid query on a laptop CPU, against <1 ms for BM25 alone. Over 5k documents, approximate nearest-neighbour search buys nothing measurable; see [ANN: what ScaNN does and doesn't buy here](#ann-what-scann-does-and-doesnt-buy-here).

| SciFact test · 300 queries · 5,183 docs | nDCG@10 | Recall@10 | p50 latency | p95 latency |
|---|---:|---:|---:|---:|
| BM25 (from scratch) | 0.6638 | 0.7834 | 0.21 ms | 0.37 ms |
| Dense, exact | 0.6451 | 0.7833 | 13.55 ms | 18.54 ms |
| Hybrid RRF (BM25 + ScaNN) | 0.6987 | 0.8443 | 12.42 ms | 17.42 ms |
| **Hybrid + LambdaMART (BM25 + ScaNN)** | **0.7389** | **0.8816** | 13.40 ms | 18.44 ms |

<sub>Clean GitHub Actions Ubuntu runner (AMD EPYC 9V45, 2 vCPU, 7.7 GB RAM), end-to-end single-query latency including query embedding. Full table with all seven systems and confidence intervals: [Benchmark](#benchmark).</sub>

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

From the clean Linux benchmark run ([`results/linux-ci/sample-queries.txt`](results/linux-ci/sample-queries.txt)), ScaNN backend:

```text
$ hybridsearch query "vitamin D deficiency increases fracture risk" --index-dir indexes/scifact --mode hybrid --backend scann -k 5
query: 'vitamin D deficiency increases fracture risk'   mode: hybrid (scann)   total: 40.9 ms
  1. [9555784]   0.4500  Vitamin d deficiency in postmenopausal women - biological correlates.  (bm25#2, dense#1)
  2. [4462079]   0.3429  Estimation of optimal serum concentrations of 25-hydroxyvitamin D for multiple h  (bm25#4, dense#2)
  3. [23267371]   0.2917  Vitamin D: The "sunshine" vitamin.  (bm25#3, dense#5)
  4. [275294]   0.2738  Environmental factors that influence the cutaneous production of vitamin D  (bm25#1, dense#39)
  5. [30720103]   0.2679  Vitamin D status: measurement, interpretation, and clinical application.  (bm25#5, dense#4)

$ hybridsearch query "vitamin D deficiency increases fracture risk" --index-dir indexes/scifact --mode rerank --backend scann -k 5
query: 'vitamin D deficiency increases fracture risk'   mode: rerank (scann)   total: 33.5 ms
  1. [9555784]   1.8216  Vitamin d deficiency in postmenopausal women - biological correlates.  (bm25#2, dense#1)
  2. [4462079]   1.6355  Estimation of optimal serum concentrations of 25-hydroxyvitamin D for multiple h  (bm25#4, dense#2)
  3. [275294]   1.3484  Environmental factors that influence the cutaneous production of vitamin D  (bm25#1, dense#39)
  4. [30720103]   0.6538  Vitamin D status: measurement, interpretation, and clinical application.  (bm25#5, dense#4)
  5. [11246427]   0.4887  Effect of alendronate on risk of fracture in women with low bone density but wit  (bm25#9, dense#18)
```

The hybrid score is the RRF score. With k = 3, a document ranked #2 in BM25 and #1 in dense scores 1/5 + 1/4 = 0.45. Single CLI invocations include one-off process start-up work, so use the benchmark for latency, not these totals.

## Demo

`hybridsearch serve` starts a local page with four ranking columns side by side and an inspector. Click any result to see its rank in every mode, its per-term BM25 contributions, its cosine similarity, the RRF arithmetic, and the reranker's SHAP contributions. ▲/▼ badges show movement relative to the previous stage (BM25 → hybrid → rerank). The page has three built-in examples: an exact-keyword query, a paraphrase, and a failure case.

**Paraphrase.** The relevant abstract says *"autoimmunity"* and the query says *"autoimmune"*. The S-stemmer doesn't conflate them, so BM25 ranks the abstract #359. Dense ranks it #1, and fusion and the reranker keep it at #1.

![Demo: paraphrase query](docs/demo-paraphrase.png)

**Exact keyword.** *"Ivermectin is used to treat onchocerciasis."* The relevant abstract is dense rank #508, but `onchocerciasis` (df = 1) gives BM25 rank #1. RRF keeps it at #1.

![Demo: exact keyword query](docs/demo-exact-keyword.png)

## Benchmark

### Protocol
- **Data:** BEIR SciFact with its official qrels. 5,183 abstracts; each corpus record (one abstract with a stable `_id`) is the retrieval and evaluation unit, exactly as in the qrels. 300 official **test** queries (339 relevant pairs). The 809 BEIR **train** queries are split deterministically by hashed ID (seed 13) into 647 train and 162 val.
- **Tuning used train queries only.** BM25 `k1 ∈ {0.6, 0.9, 1.2, 1.5}` × `b ∈ {0.3, 0.5, 0.75, 0.9}`, then RRF `k ∈ {1, 3, 5, 10, 20, 30, 60, 100}` × candidate depth `{50, 100, 200}`. Selected: k1 = 1.2, b = 0.5, RRF k = 3, depth = 100 ([`tuning.json`](results/linux-ci/tuning.json)). The first grid stopped at k = 10, which was its edge, so it was widened *before* any test query was run.
- **Reranker:** LightGBM `lambdarank`, fit on the 647 train queries and early-stopped on the 162 val queries. 19 train and 4 val queries had no relevant document in the candidate pool and were dropped (they give no gradient). 172 trees; val nDCG@10 went from 0.736 (hybrid) to 0.789 (reranked), which is optimistic because val drove early stopping ([`reranker.json`](results/linux-ci/reranker.json)).
- **Test queries were run only after all settings were frozen.** The exact-backend systems were first run on the Windows laptop, then everything was re-run from scratch on Linux with identical settings.
- **Latency** is the wall-clock time of one `Searcher.search()` call, one query at a time. It covers tokenization, query embedding (batch of 1, CPU), retrieval, fusion, feature extraction and reranking. Each system gets 20 warm-up queries from the *val* split, then 300 timed test queries; systems run one after another. Values are p50 and p95 over the 300 queries.
- **Significance:** paired bootstrap over queries (10,000 resamples, seed 13). Δ is the mean nDCG@10 difference vs BM25, with a 95% CI.

### Results: all modes, same 300 test queries
Run on a clean GitHub Actions runner from [`benchmark.yml`](.github/workflows/benchmark.yml) at commit `0e1576e`. Raw per-query outputs: [`results/linux-ci/test/raw/`](results/linux-ci/test/raw/). Summary: [`summary.json`](results/linux-ci/test/summary.json).
Hardware: AMD EPYC 9V45, 2 vCPU, 7.7 GB RAM, Ubuntu (Azure), Python 3.13.18, torch 2.15.0+cpu with 1 intra-op thread, ScaNN 1.4.2.

| System | Dense backend | nDCG@10 | Recall@10 | p50 ms | p95 ms | Δ nDCG@10 vs BM25 [95% CI] |
|---|---|---:|---:|---:|---:|---|
| `bm25` | — | 0.6638 | 0.7834 | 0.21 | 0.37 | — |
| `dense-exact` | exact | 0.6451 | 0.7833 | 13.55 | 18.54 | −0.019 [−0.056, +0.019] |
| `dense-scann` | ScaNN | 0.6167 | 0.7400 | 11.72 | 16.73 | −0.047 [−0.089, −0.005] |
| `hybrid-exact` | exact | 0.7103 | 0.8410 | 14.42 | 19.92 | +0.047 [+0.024, +0.070] |
| `hybrid-scann` | ScaNN | 0.6987 | 0.8443 | 12.42 | 17.42 | +0.035 [+0.011, +0.060] |
| `rerank-exact` | exact | **0.7411** | 0.8766 | 15.75 | 21.37 | **+0.077 [+0.053, +0.103]** |
| `rerank-scann` | ScaNN | 0.7389 | **0.8816** | 13.40 | 18.44 | +0.075 [+0.050, +0.102] |

**ANN quality, measured separately from relevance.** For the same query vectors, ScaNN's top-k overlaps exact search's top-k at **0.932 @10** and **0.887 @100** (tree with 64 leaves, 16 searched, asymmetric hashing, exact re-scoring of 200). Vector search alone takes **0.126 ms exact vs 0.070 ms ScaNN** at p50.

**Second machine (Windows laptop, exact backend only).** AMD Ryzen 7 7840HS, 8 torch threads ([`results/windows-local/test`](results/windows-local/test/summary.md)). nDCG@10 and Recall@10 match the Linux run exactly, and **all 300 top-10 lists are identical across the two OSes** for every exact system. p50 latencies: BM25 0.60 ms, dense 14.74 ms, hybrid 16.21 ms, rerank 18.51 ms.

### Where the time goes (Linux, mean ms per query)
| System | BM25 | Query encode | Vector search | Fusion | Rerank | Total |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 0.22 | — | — | — | — | 0.22 |
| hybrid-exact | 0.46 | 13.44 | 0.40 | 0.60 | — | 14.97 |
| hybrid-scann | 0.38 | 11.76 | 0.21 | 0.50 | — | 12.90 |
| rerank-scann | 0.38 | 11.87 | 0.21 | 0.52 | 0.81 | 13.86 |

Query encoding is about 90% of hybrid latency. The ~1.7 ms gap between the exact and ScaNN rows is mostly in the **encode** column, which does identical work in both. So it's run-to-run drift on a shared 2-vCPU VM, not an ANN speedup. ScaNN saves only ~0.2 ms of vector search here.

### Index build time and size
| Component | Linux CI build | Windows laptop build | On disk |
|---|---:|---:|---:|
| BM25 inverted index (32,199 terms, 533,552 postings) | 1.0 s | 2.1 s | 4.98 MB |
| Dense embeddings (5,183 × 384 float32) | 412.8 s (1 thread) | 185.4 s (8 threads) | 7.96 MB |
| ScaNN index | 0.8 s | not supported | 9.22 MB |
| LambdaMART (candidate generation + training) | 15.7 s | 17.6 s | 0.32 MB |

### Ablation: what each piece contributes (nDCG@10, test)
| Step | From → to | Δ | Queries better / worse / same |
|---|---|---:|---|
| Add dense to BM25 (RRF) | 0.6638 → 0.7103 | +0.047 | 66 / 34 / 200 |
| Add BM25 to dense (RRF) | 0.6451 → 0.7103 | +0.065 | 73 / 38 / 189 |
| Add LambdaMART reranker | 0.7103 → 0.7411 | +0.031 | 61 / 28 / 211 |
| Swap exact → ScaNN (hybrid) | 0.7103 → 0.6987 | −0.012 | 9 / 14 / 277 |
| Swap exact → ScaNN (reranked) | 0.7411 → 0.7389 | −0.002 | 18 / 11 / 271 |
| RRF k = 60 (textbook) vs tuned k = 3 | train: 0.6953 vs 0.7173 | +0.022 | (train queries; test not run at k = 60) |

### What the results support
1. **Hybrid helps, and the gain is statistically clear.** BM25 + dense with RRF beats BM25 by +0.047 nDCG@10 (CI excludes 0). Dense retrieval alone does **not** beat BM25 on SciFact (CI includes 0). The two retrievers fail on different queries: rare entity names favor BM25, vocabulary mismatch favors dense.
2. **The cost is the query encoder, not the index.** A CPU MiniLM forward pass takes ~12–14 ms per query, roughly 60× BM25's p50 on the CI runner (25× on the laptop). Fusion adds ~0.5 ms and the reranker ~0.8 ms.
3. **A learned reranker adds another +0.031** for about 1 ms. Its largest gain-importance feature is the RRF score itself; document length and the raw BM25/cosine scores follow.
4. **ANN is the wrong tool at 5k documents.** Exact search over 5,183 vectors takes 0.13 ms. ScaNN saves ~0.06 ms and loses 6.8% of the top-10 neighbours, which costs dense-only 0.028 nDCG. Hybrid fusion and reranking absorb most of that loss (−0.002 after reranking).
5. **ANN pays off at scale.** In a synthetic test that is not SciFact (below), ScaNN is 24× faster than exact search at 100k vectors and 73× faster at 1M, at 0.91–0.97 neighbour recall@10.

## One query that improved, one that got worse, one that failed

All values are per-query nDCG@10 on the test split, from the raw files.

**Improved: Q1278.** *"The treatment of cancer patients with co-IR blockade does not cause any adverse autoimmune events."* BM25 **0.0** → dense 1.0 → hybrid **1.0** → rerank 1.0.
The relevant abstract (*"Is autoimmunity the Achilles' heel of cancer immunotherapy?"*) uses "autoimmunity", "immunotherapy" and "checkpoint". The query's "autoimmune", "blockade" and "co-IR" never match it lexically; the S-stemmer doesn't conflate *autoimmune*/*autoimmunity*. BM25 ranks it #359, dense ranks it #1, and RRF keeps it at #1 because the BM25 list doesn't contain it at all (see the first screenshot).

**Got worse: Q1363.** *"Venules have a thinner or absent smooth layer compared to arterioles."* BM25 **1.0** → hybrid **0.5** (exact), 0.63 (ScaNN) → rerank 0.5.
The relevant abstract is BM25 #1 thanks to the rare terms *venule* and *arteriole*, but dense rank #63 (it is about angiogenesis patches, not vessel anatomy). With RRF k = 3 its score is 1/4 + 1/66 ≈ 0.265. Two documents beat it: one at dense #1 / BM25 #14 (1/4 + 1/17 ≈ 0.309) and one at BM25 #6 / dense #3 (1/9 + 1/6 ≈ 0.278). It drops to #3. A document that is strong in one list and weak in the other loses to documents that are reasonable in both, and the reranker doesn't recover it.

**Reranker made it worse: Q75.** *"Active H. pylori urease has a polymeric structure that compromises two subunits, UreA and UreB."* hybrid **1.0** → rerank **0.43**. In hybrid, the relevant abstract is #1 (BM25 #3, dense #2). The reranker promotes the document with the highest BM25 score (BM25 #1, score 38.7, weaker cosine 0.48) and a dense-#1 document above it, and the relevant abstract falls to #4. 28 of 300 queries got worse after reranking (61 got better).

**Failed everywhere: Q1110.** *"Suboptimal nutrition is not predictive of chronic disease."* nDCG@10 = 0 in all seven systems.
The only relevant abstract is a Global Burden of Disease risk-factor study. It shares just one analysed term with the claim ("disease"), and the connection (*dietary risks → chronic disease burden*) needs inference. It ranks **#705 in BM25 and #416 in dense**, outside both top-100 candidate lists, so neither fusion nor the reranker ever sees it. **27 of 300 test queries** score 0 in every system. Candidate-generation recall, not ranking, is the ceiling for those.

## ANN: what ScaNN does and doesn't buy here

| Corpus | Vectors | Exact p50 / p95 | ScaNN p50 / p95 | Speedup (p50) | Neighbour recall@10 | ScaNN build |
|---|---:|---:|---:|---:|---:|---:|
| SciFact (real) | 5,183 | 0.126 / — ms | 0.070 / — ms | 1.8× | 0.932 | 0.8 s |
| Synthetic | 100,000 | 4.18 / 4.36 ms | 0.173 / 0.195 ms | 24× | 0.910 | 16.4 s |
| Synthetic | 1,000,000 | 42.7 / 64.2 ms | 0.585 / 0.682 ms | 73× | 0.967 | 71.1 s |

**Synthetic rows:** [`scripts/ann_scaling.py`](scripts/ann_scaling.py), [`results/linux-ci/ann_scaling.json`](results/linux-ci/ann_scaling.json). Vectors are real SciFact document embeddings resampled with Gaussian jitter (σ = 0.05) and re-normalised; queries are the 300 real test-query embeddings. Only **vector search** is timed; there are no relevance labels, so these rows say nothing about nDCG. ScaNN used √N leaves, searched N/20 of them, and exact re-scoring of 100. Same 2-vCPU CI runner.

## Tests and CI

```bash
pytest -rs          # 33 tests on Linux; the ScaNN module auto-skips where ScaNN isn't installed
ruff check src tests scripts
```

| Test file | Covers |
|---|---|
| `test_bm25.py` | hand-calculated BM25 fixture (exact float match), repeated query terms, empty corpus/query/stopword-only/OOV queries, duplicate IDs, deterministic ties regardless of insertion order (including at the k cut-off), save/reload, tamper detection, tokenizer |
| `test_fusion_metrics.py` | RRF with missing results, an empty list, ties, source order, duplicates, weights; hand-calculated nDCG/recall; bootstrap |
| `test_dense.py` | test encoder determinism, exact search vs brute force, dense ties, manifest compatibility (wrong corpus / wrong encoder), ScaNN-unavailable raises instead of falling back |
| `test_scann.py` | ScaNN vs exact recall, exact re-scoring, reload, wrong-corpus rejection, tiny-corpus brute-force mode, reload from relative and moved directories |
| `test_rerank.py` | LambdaMART learns a planted signal, determinism, SHAP sums to prediction, save/reload |
| `test_e2e.py` | CLI build → query (all modes) → evaluate on a tiny fixture; reranker skips on too little data; BM25-only index; disjoint deterministic splits |

All unit and smoke tests are **offline**. They use a test-only hashing encoder, so no model or dataset is downloaded. [`ci.yml`](.github/workflows/ci.yml) runs lint and tests on `ubuntu-latest` (with ScaNN) and `windows-latest` (without) on every push. [`benchmark.yml`](.github/workflows/benchmark.yml) is the manual end-to-end run that downloads data and the model.

## Project structure

```text
src/hybridsearch/
  analysis.py     tokenizer (NFKC, lowercase, stopwords, S-stemmer)
  bm25.py         inverted index, BM25 scoring, explain(), persistence
  ranking.py      deterministic top-k (score desc, doc ID asc)
  corpus.py       JSONL loading, ID validation, ID fingerprints
  dense.py        pinned MiniLM encoder, test encoder, exact + ScaNN searchers
  fusion.py       reciprocal rank fusion
  rerank.py       LambdaMART training/inference, SHAP contributions
  pipeline.py     index build + Searcher (bm25 | dense | hybrid | rerank)
  experiments.py  tuning, LTR data collection, benchmark, bootstrap
  data.py         SciFact download/verification, qrels, query splits
  metrics.py      nDCG@k, Recall@k, percentiles
  cli.py          `hybridsearch` command
  demo/           stdlib HTTP server + single-page UI
scripts/ann_scaling.py   synthetic ANN scaling benchmark
tests/                   offline unit + smoke tests
results/linux-ci/        clean-runner benchmark outputs (raw + summary)
results/windows-local/   laptop tuning, reranker report, exact-only test run
docs/                    demo screenshots
```

## Known limitations
- **One small dataset.** SciFact has 5,183 documents and 300 test queries. Gains are measured with CIs, but nothing here shows behaviour at production scale or in other domains.
- **ScaNN only on Linux.** It is not runnable on native Windows; the ScaNN numbers come from a CI VM, not the dev laptop. ScaNN's tree training is **not seeded**, so neighbour recall varies somewhat between builds (an early CI test run hit 0.82 on a synthetic fixture where another build passed ≥ 0.9). The benchmark reports one build. ScaNN parameters were not tuned for recall.
- **CI latency is noisy.** Shared 2-vCPU runner, torch with 1 thread, systems timed one after another. Treat sub-2 ms differences as noise.
- **The S-stemmer is deliberately light.** It misses *autoimmune*/*autoimmunity*-type conflations that a Porter stemmer would catch, which probably costs BM25 a little on SciFact.
- **The reranker has a small training set.** 628 queries and 706 positives, binary labels, 8 features. Val nDCG is optimistic because val drove early stopping; the test number is the honest one. Training used the exact backend; the same model is applied to ScaNN candidates.
- **Dense model choice.** all-MiniLM-L6-v2 is small and general-purpose, chosen for CPU speed. Stronger or domain-tuned encoders would likely change the BM25-vs-dense comparison.
- **Demo:** single-process stdlib server on 127.0.0.1 for local inspection only.
- **Not tested:** filtering, incremental index updates, sharding, query caching, concurrent load.

## What I should be able to explain in an interview
- **Inverted index layout.** Why CSR-style postings (offsets + doc array + tf array) instead of a dict of lists, and how a query scores only the postings of its terms (term-at-a-time accumulation into a score array).
- **BM25 math.** What `k1` (tf saturation) and `b` (length normalisation) do. Why the IDF here is `ln(1 + (N − df + 0.5)/(df + 0.5))` (non-negative, Lucene-style). Walk through the hand-calculated test fixture.
- **Determinism.** Why ties are broken by external doc ID, and why top-k keeps *every* item tied at the cut-off before sorting (partition order isn't stable). This is what makes Windows and Linux produce identical top-10s.
- **Exact vs approximate search.** Exact is the correctness baseline. ANN recall (overlap with exact neighbours) is a different metric from relevance recall (overlap with labelled documents). Know what ScaNN's tree partitioning, anisotropic quantisation and re-ordering each do, and why ANN gave 1.8× at 5k vectors but 73× at 1M.
- **RRF.** Rank-based, so no score calibration between BM25 and cosine is needed. What `k` controls (small k = top ranks dominate) and why the tuned k = 3 beat the textbook 60 by 0.022 on train. Q1363 shows the downside: consensus can beat a single strong match.
- **Learning to rank.** LambdaMART = gradient-boosted trees optimising a listwise, nDCG-aware lambda gradient. Why queries are groups, why queries with no positive in the pool are dropped, how train/val/test query IDs are kept disjoint, and how SHAP explains one document's score.
- **Evaluation hygiene.** Tune on train, early-stop on val, run test once after freezing settings. Why the first RRF grid was widened before test was touched. Paired bootstrap CIs, and why dense-vs-BM25 is *not* significant here.
- **Latency budgeting.** 90% of hybrid latency is the CPU query encoder. Options, roughly from simplest: a smaller or quantised encoder, ONNX/int8, batching, caching popular queries, a GPU, or skipping dense for queries BM25 already answers confidently.
- **Failure analysis.** 27 queries fail in every system because the relevant document never enters either top-100 pool. Improving those means better candidate generation (query expansion, a stronger encoder, a larger depth), not a better reranker.

## Attribution and licenses
- **Code:** MIT, see [LICENSE](LICENSE).
- **BEIR SciFact.** Wadden et al., *Fact or Fiction: Verifying Scientific Claims*, EMNLP 2020 ([allenai/scifact](https://github.com/allenai/scifact)), as packaged by Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS 2021 Datasets and Benchmarks. SciFact is distributed under **CC BY-NC 2.0**. It is **not** redistributed here: `hybridsearch download-scifact` fetches it from the BEIR host and verifies MD5 `5f7d1de60b170fc8027bb7898e2efca1` ([provenance](results/linux-ci/PROVENANCE.json)). The committed raw results (`results/*/raw/`) contain only query/document IDs, scores and metrics. The summaries, sample output and screenshots include a small number of SciFact query strings and document titles for analysis. They are attributed here and used non-commercially under CC BY-NC 2.0.
- **Model:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, **Apache-2.0**. Weights are downloaded at build time and not committed.
- **Libraries:** [ScaNN](https://github.com/google-research/google-research/tree/master/scann) (Apache-2.0), [LightGBM](https://github.com/microsoft/LightGBM) (MIT), [sentence-transformers](https://github.com/UKPLab/sentence-transformers) (Apache-2.0), PyTorch (BSD-3), NumPy (BSD-3). Exact versions: [`requirements.txt`](requirements.txt), plus the full Linux lock captured by CI at [`results/linux-ci/pip-freeze.txt`](results/linux-ci/pip-freeze.txt).
- **Method references:** Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009); Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion* (SIGIR 2009); Burges, *From RankNet to LambdaRank to LambdaMART* (2010); Guo et al., *Accelerating Large-Scale Inference with Anisotropic Vector Quantization* (ICML 2020); Harman, *How effective is suffixing?* (JASIS 1991).

