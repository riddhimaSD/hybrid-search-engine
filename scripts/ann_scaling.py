"""ANN scaling micro-benchmark: exact (NumPy brute force) vs ScaNN.

SciFact has only 5,183 documents, far too few for approximate search to beat
a single matrix-vector product. This script measures *vector search only*
(no encoding, no BM25) on larger **synthetic** corpora derived from the real
SciFact document embeddings:

    vector_i = normalise(real_doc_embedding[random] + N(0, sigma^2 I))

and uses the real SciFact test-query embeddings as queries. The numbers say
how latency and neighbour recall scale with corpus size; they say nothing
about relevance (there are no labels for synthetic vectors).

Usage (Linux, after `hybridsearch build ... --scann`):
    python scripts/ann_scaling.py --index-dir indexes/scifact \
        --dataset-dir data/scifact --sizes 100000,1000000 --out results/x.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict

import numpy as np

from hybridsearch.data import Dataset
from hybridsearch.dense import DenseStore, ExactDenseSearcher, ScannConfig, ScannSearcher
from hybridsearch.experiments import environment_info
from hybridsearch.metrics import percentile
from hybridsearch.pipeline import SearchConfig, Searcher


def synthetic(base: np.ndarray, n: int, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n, base.shape[1]), dtype=np.float32)
    chunk = 100_000
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        x = base[rng.integers(0, base.shape[0], hi - lo)]
        x = x + rng.normal(scale=sigma, size=x.shape).astype(np.float32)
        out[lo:hi] = x / np.linalg.norm(x, axis=1, keepdims=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--dataset-dir", required=True)
    ap.add_argument("--sizes", default="100000,1000000")
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    searcher = Searcher(a.index_dir, load_reranker=False)
    cfg = SearchConfig.load(a.index_dir)
    ds = Dataset(a.dataset_dir)
    qvecs = searcher.encoder.encode([ds.queries[q] for q in ds.test_qids], batch_size=64)
    base = searcher.store.embeddings
    results = []
    for n in (int(s) for s in a.sizes.split(",")):
        emb = synthetic(base, n, a.sigma, a.seed)
        store = DenseStore([f"s{i:08d}" for i in range(n)], emb, cfg.encoder)
        leaves = int(round(np.sqrt(n)))
        scfg = ScannConfig(num_leaves=leaves, num_leaves_to_search=max(10, leaves // 20),
                           training_sample_size=min(n, 250_000), reorder=100)
        t0 = time.perf_counter()
        scann = ScannSearcher.build(store, scfg)
        build_s = time.perf_counter() - t0
        exact = ExactDenseSearcher(store)
        for q in qvecs[:20]:
            exact.search(q, a.k)
            scann.search(q, a.k)
        te, ts, rec = [], [], []
        for q in qvecs:
            t0 = time.perf_counter()
            e_ids, _ = exact.search(q, a.k)
            t1 = time.perf_counter()
            s_ids, _ = scann.search(q, a.k)
            t2 = time.perf_counter()
            te.append((t1 - t0) * 1000)
            ts.append((t2 - t1) * 1000)
            rec.append(len(set(e_ids) & set(s_ids)) / a.k)
        row = {
            "num_vectors": n, "dim": int(emb.shape[1]), "queries": len(qvecs),
            "scann_config": asdict(scfg), "scann_build_seconds": build_s,
            "exact_ms": {"p50": percentile(te, 50), "p95": percentile(te, 95)},
            "scann_ms": {"p50": percentile(ts, 50), "p95": percentile(ts, 95)},
            f"neighbor_recall@{a.k}": float(np.mean(rec)),
        }
        row["speedup_p50"] = row["exact_ms"]["p50"] / row["scann_ms"]["p50"]
        print(json.dumps(row))
        results.append(row)
        del emb, store, scann, exact
    out = {"description": "SYNTHETIC vectors (jittered real SciFact doc embeddings); "
                          "vector search only; real SciFact test queries",
           "sigma": a.sigma, "seed": a.seed, "k": a.k, "rows": results,
           "environment": environment_info()}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
