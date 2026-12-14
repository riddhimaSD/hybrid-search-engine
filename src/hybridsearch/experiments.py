"""Tuning, reranker training and the benchmark harness.

Protocol (enforced here, not just documented):
* ``tune`` and ``train-reranker`` only ever read the BEIR *train* qrels,
  split deterministically into train (80%) / val (20%) query IDs.
* ``evaluate --split test`` uses official test queries. Warm-up queries are
  drawn from the val split so no test query is run before it is timed.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from importlib import metadata
from pathlib import Path

import numpy as np

from .data import Dataset
from .fusion import reciprocal_rank_fusion
from .metrics import ndcg_at_k, percentile, recall_at_k
from .pipeline import Searcher, dir_size
from .ranking import top_k
from .rerank import LambdaMARTParams, train_lambdamart

SYSTEMS: dict[str, tuple[str, str | None]] = {
    "bm25": ("bm25", None),
    "dense-exact": ("dense", "exact"),
    "dense-scann": ("dense", "scann"),
    "hybrid-exact": ("hybrid", "exact"),
    "hybrid-scann": ("hybrid", "scann"),
    "rerank-exact": ("rerank", "exact"),
    "rerank-scann": ("rerank", "scann"),
}
BM25_GRID = [(k1, b) for k1 in (0.6, 0.9, 1.2, 1.5) for b in (0.3, 0.5, 0.75, 0.9)]
RRF_K_GRID = (1, 3, 5, 10, 20, 30, 60, 100)
DEPTH_GRID = (50, 100, 200)


def _mean(xs) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")


# --------------------------------------------------------------- environment
def environment_info(encoder_threads: int | None = None) -> dict:
    cpu = platform.processor()
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    elif sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    ram_gb = None
    try:
        if sys.platform.startswith("linux"):
            kb = int(next(line for line in Path("/proc/meminfo").read_text().splitlines()
                          if line.startswith("MemTotal")).split()[1])
            ram_gb = round(kb / 1024 / 1024, 1)
        elif sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            ram_gb = round(ms.ullTotalPhys / 1024**3, 1)
    except Exception:
        pass
    versions = {}
    for pkg in ("numpy", "torch", "sentence-transformers", "transformers", "lightgbm", "scann"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    commit = None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except Exception:
        pass
    return {
        "cpu": cpu, "logical_cpus": os.cpu_count(), "ram_gb": ram_gb,
        "os": platform.platform(), "python": platform.python_version(),
        "packages": versions, "torch_threads": encoder_threads,
        "git_commit": commit,
        "github_actions_runner": os.environ.get("RUNNER_NAME"),
    }


# -------------------------------------------------------------------- tuning
def tune(searcher: Searcher, ds: Dataset, backend: str = "exact") -> dict:
    """Grid-search BM25 k1/b, then RRF k and candidate depth, on *train* queries.
    Reports the chosen setting on *val* queries too. Writes config.json."""
    train_q, qrels = ds.split("train")
    val_q, _ = ds.split("val")
    bm = searcher.bm25
    t0 = time.perf_counter()

    def bm25_ndcg(qids, params) -> float:
        return _mean([ndcg_at_k([d for d, _ in bm.search(ds.queries[q], 10, params)],
                                qrels[q]) for q in qids])

    from .bm25 import BM25Params
    grid = []
    for k1, b in BM25_GRID:
        grid.append({"k1": k1, "b": b, "train_ndcg@10": bm25_ndcg(train_q, BM25Params(k1, b))})
    best = max(grid, key=lambda r: (r["train_ndcg@10"], -abs(r["k1"] - 0.9), -abs(r["b"] - 0.4)))
    searcher.config.bm25_k1, searcher.config.bm25_b = best["k1"], best["b"]
    best_params = searcher.config.bm25_params

    max_depth = max(DEPTH_GRID)
    qids = train_q + val_q
    qvecs = searcher.encoder.encode([ds.queries[q] for q in qids], batch_size=64)
    dense_searcher = searcher.backend(backend)
    doc_ids = bm.doc_ids
    lists = {}
    for q, qv in zip(qids, qvecs, strict=True):
        ts = bm.score_query(ds.queries[q], best_params)
        b_ids = top_k(ts.scores, ts.candidates, max_depth, bm.tie_rank)
        d_ids, _ = dense_searcher.search(qv, max_depth)
        lists[q] = ([doc_ids[i] for i in b_ids], [doc_ids[i] for i in d_ids])

    def rrf_ndcg(qs, k, depth) -> float:
        out = []
        for q in qs:
            b_l, d_l = lists[q]
            fused = reciprocal_rank_fusion({"bm25": b_l[:depth], "dense": d_l[:depth]}, k=k,
                                           limit=10)
            out.append(ndcg_at_k([h.doc_id for h in fused], qrels[q]))
        return _mean(out)

    rrf_grid = [{"rrf_k": k, "depth": depth, "train_ndcg@10": rrf_ndcg(train_q, k, depth)}
                for depth in DEPTH_GRID for k in RRF_K_GRID]
    best_rrf = max(rrf_grid, key=lambda r: (r["train_ndcg@10"], -abs(r["rrf_k"] - 60),
                                            -r["depth"]))
    searcher.config.rrf_k, searcher.config.depth = best_rrf["rrf_k"], best_rrf["depth"]
    searcher.config.tuned_on = f"scifact-train ({len(train_q)} queries), backend={backend}"
    searcher.config.save(searcher.index_dir)
    return {
        "split_sizes": {"train": len(train_q), "val": len(val_q)},
        "backend": backend,
        "bm25_grid": grid, "bm25_best": best,
        "bm25_best_val_ndcg@10": bm25_ndcg(val_q, best_params),
        "rrf_grid": rrf_grid, "rrf_best": best_rrf,
        "rrf_best_val_ndcg@10": rrf_ndcg(val_q, best_rrf["rrf_k"], best_rrf["depth"]),
        "seconds": time.perf_counter() - t0,
        "final_config": asdict(searcher.config),
    }


# ------------------------------------------------------------- LTR training
def collect_ltr(searcher: Searcher, ds: Dataset, qids: list[str],
                qrels: dict, backend: str) -> dict:
    qvecs = searcher.encoder.encode([ds.queries[q] for q in qids], batch_size=64)
    xs, ys, groups, kept, no_pos = [], [], [], [], []
    recall_at_depth = []
    for q, qv in zip(qids, qvecs, strict=True):
        cand = searcher.candidates(ds.queries[q], backend, qvec=qv)
        labels = np.array([qrels[q].get(searcher.bm25.doc_ids[i], 0) for i in cand.ids])
        rel_total = sum(1 for r in qrels[q].values() if r > 0)
        recall_at_depth.append((labels > 0).sum() / rel_total if rel_total else 0.0)
        if cand.ids.size == 0 or labels.max() <= 0:
            no_pos.append(q)  # no learning signal for lambdarank
            continue
        xs.append(cand.features())
        ys.append(labels)
        groups.append(cand.ids.size)
        kept.append(q)
    return {
        "x": np.vstack(xs) if xs else np.zeros((0, 8)),
        "y": np.concatenate(ys) if ys else np.zeros(0),
        "groups": groups, "qids": kept, "dropped_no_positive": no_pos,
        "candidate_recall": _mean(recall_at_depth),
    }


def train_reranker(searcher: Searcher, ds: Dataset, backend: str = "exact",
                   params: LambdaMARTParams = LambdaMARTParams(), min_queries: int = 100) -> dict:
    train_q, qrels = ds.split("train")
    val_q, _ = ds.split("val")
    t0 = time.perf_counter()
    tr = collect_ltr(searcher, ds, train_q, qrels, backend)
    va = collect_ltr(searcher, ds, val_q, qrels, backend)
    if len(tr["qids"]) < min_queries or len(va["qids"]) < 20:
        return {"status": "skipped-insufficient-data", "train_queries": len(tr["qids"]),
                "val_queries": len(va["qids"])}
    reranker, report = train_lambdamart(
        tr["x"], tr["y"], tr["groups"], va["x"], va["y"], va["groups"], params,
        manifest_extra={"trained_with_backend": backend,
                        "search_config": asdict(searcher.config),
                        "train_qids": tr["qids"], "val_qids": va["qids"]},
    )
    reranker.save(searcher.index_dir / "reranker")
    searcher.reranker = reranker

    # Held-out check on ALL val queries (including those with no positive candidate).
    hybrid, rr = [], []
    for q in val_q:
        hybrid.append(ndcg_at_k([h.doc_id for h in searcher.search(
            ds.queries[q], "hybrid", backend, 10).hits], qrels[q]))
        rr.append(ndcg_at_k([h.doc_id for h in searcher.search(
            ds.queries[q], "rerank", backend, 10).hits], qrels[q]))
    return {
        "status": "trained", "backend": backend, "seconds": time.perf_counter() - t0,
        "train": {"queries": len(tr["qids"]), "rows": int(tr["y"].size),
                  "positives": int((tr["y"] > 0).sum()),
                  "dropped_no_positive": len(tr["dropped_no_positive"]),
                  "candidate_recall": tr["candidate_recall"]},
        "val": {"queries_used_for_early_stopping": len(va["qids"]),
                "dropped_no_positive": len(va["dropped_no_positive"]),
                "candidate_recall": va["candidate_recall"],
                "all_val_queries": len(val_q),
                "hybrid_ndcg@10": _mean(hybrid), "rerank_ndcg@10": _mean(rr)},
        "lightgbm": report,
    }


# ----------------------------------------------------------------- benchmark
def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 13) -> dict:
    """95% CI of mean(b - a) by resampling queries with replacement."""
    rng = np.random.default_rng(seed)
    diff = b - a
    idx = rng.integers(0, diff.size, size=(n, diff.size))
    means = diff[idx].mean(axis=1)
    return {"mean_delta": float(diff.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "p_delta_le_0": float((means <= 0).mean())}


def evaluate(searcher: Searcher, ds: Dataset, systems: list[str], out_dir: str | Path,
             split: str = "test", k: int = 10, warmup: int = 20,
             baseline: str = "bm25") -> dict:
    out_dir = Path(out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    qids, qrels = ds.split(split)
    warm_qids = ds.split("val")[0][:warmup] if split == "test" else qids[:warmup]
    summary: dict = {"split": split, "num_queries": len(qids), "k": k,
                     "warmup_queries": len(warm_qids), "warmup_source": "val split",
                     "num_docs": searcher.bm25.num_docs,
                     "search_config": asdict(searcher.config), "systems": {}}
    per_query: dict[str, dict[str, float]] = {}
    for name in systems:
        mode, backend = SYSTEMS[name]
        for q in warm_qids:
            searcher.search(ds.queries[q], mode, backend or "exact", k)
        lat, ndcgs, recalls, stage = [], [], [], {}
        with open(out_dir / "raw" / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for q in qids:
                t0 = time.perf_counter()
                res = searcher.search(ds.queries[q], mode, backend or "exact", k)
                ms = (time.perf_counter() - t0) * 1000.0
                ranked = [h.doc_id for h in res.hits]
                n10, r10 = ndcg_at_k(ranked, qrels[q], k), recall_at_k(ranked, qrels[q], k)
                lat.append(ms)
                ndcgs.append(n10)
                recalls.append(r10)
                for st, v in res.timings_ms.items():
                    stage.setdefault(st, []).append(v)
                fh.write(json.dumps({
                    "qid": q, "latency_ms": round(ms, 4),
                    "stage_ms": {s: round(v, 4) for s, v in res.timings_ms.items()},
                    f"ndcg@{k}": n10, f"recall@{k}": r10,
                    "hits": [[h.doc_id, round(h.score, 6)] for h in res.hits],
                }) + "\n")
        per_query[name] = dict(zip(qids, ndcgs, strict=True))
        summary["systems"][name] = {
            "mode": mode, "backend": backend,
            f"ndcg@{k}": _mean(ndcgs), f"recall@{k}": _mean(recalls),
            "latency_ms": {"p50": percentile(lat, 50), "p95": percentile(lat, 95),
                           "mean": _mean(lat), "timed_queries": len(lat)},
            "stage_ms_mean": {s: _mean(v) for s, v in stage.items()},
        }
        print(f"{name:14s} nDCG@{k}={_mean(ndcgs):.4f} R@{k}={_mean(recalls):.4f} "
              f"p50={percentile(lat, 50):.2f}ms p95={percentile(lat, 95):.2f}ms")

    if baseline in per_query:
        base = np.array([per_query[baseline][q] for q in qids])
        summary["vs_baseline"] = {
            name: paired_bootstrap(base, np.array([per_query[name][q] for q in qids]))
            for name in per_query if name != baseline}
    summary["per_query_deltas"] = _notable_queries(per_query, ds, qids)
    if searcher.store is not None and (searcher.index_dir / "scann").exists() and \
            "dense-scann" in systems:
        summary["ann_vs_exact"] = ann_neighbor_recall(searcher, ds, qids)
    summary["index"] = json.loads((searcher.index_dir / "build_report.json").read_text())
    summary["index"]["sizes_now"] = {c: dir_size(searcher.index_dir / c)
                                     for c in ("bm25", "dense", "scann", "reranker")}
    summary["environment"] = environment_info(getattr(searcher.encoder, "num_threads", None))
    if searcher.reranker is not None:
        summary["reranker"] = {k2: searcher.reranker.manifest.get(k2)
                               for k2 in ("trained_with_backend", "training")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(markdown_table(summary, k), encoding="utf-8")
    return summary


def _notable_queries(per_query: dict, ds: Dataset, qids: list[str]) -> dict:
    out = {}
    for a, b in (("bm25", "hybrid-exact"), ("bm25", "hybrid-scann"),
                 ("dense-exact", "hybrid-exact"), ("hybrid-scann", "rerank-scann"),
                 ("hybrid-exact", "rerank-exact")):
        if a in per_query and b in per_query:
            deltas = sorted((per_query[b][q] - per_query[a][q], q) for q in qids)
            def fmt(d, q, a=a, b=b):
                return {"qid": q, "query": ds.queries[q], "delta": d,
                        a: per_query[a][q], b: per_query[b][q]}
            out[f"{a}->{b}"] = {
                "improved": sum(d > 0 for d, _ in deltas),
                "worse": sum(d < 0 for d, _ in deltas),
                "unchanged": sum(d == 0 for d, _ in deltas),
                "top_gains": [fmt(d, q) for d, q in deltas[::-1][:5]],
                "top_losses": [fmt(d, q) for d, q in deltas[:5]],
            }
    return out


def ann_neighbor_recall(searcher: Searcher, ds: Dataset, qids: list[str]) -> dict:
    """ScaNN vs exact *neighbour* recall and vector-search-only latency.
    Independent of relevance labels."""
    exact, scann = searcher.backend("exact"), searcher.backend("scann")
    qvecs = searcher.encoder.encode([ds.queries[q] for q in qids], batch_size=64)
    depth = searcher.config.depth
    r10, rdep, t_exact, t_scann = [], [], [], []
    for qv in qvecs[:20]:  # warm-up
        exact.search(qv, depth)
        scann.search(qv, depth)
    for qv in qvecs:
        t0 = time.perf_counter()
        e_ids, _ = exact.search(qv, depth)
        t1 = time.perf_counter()
        s_ids, _ = scann.search(qv, depth)
        t2 = time.perf_counter()
        t_exact.append((t1 - t0) * 1000)
        t_scann.append((t2 - t1) * 1000)
        r10.append(len(set(s_ids[:10]) & set(e_ids[:10])) / max(1, min(10, len(e_ids))))
        rdep.append(len(set(s_ids) & set(e_ids)) / max(1, len(e_ids)))
    return {"queries": len(qids), "depth": depth,
            "neighbor_recall@10": _mean(r10), f"neighbor_recall@{depth}": _mean(rdep),
            "vector_search_ms": {
                "exact": {"p50": percentile(t_exact, 50), "p95": percentile(t_exact, 95)},
                "scann": {"p50": percentile(t_scann, 50), "p95": percentile(t_scann, 95)}},
            "scann_config": asdict(searcher.backend("scann").config)}


def markdown_table(summary: dict, k: int = 10) -> str:
    env = summary["environment"]
    lines = [
        f"Split: **{summary['split']}** ({summary['num_queries']} queries), "
        f"corpus: {summary['num_docs']} docs, warm-up: {summary['warmup_queries']} "
        f"({summary['warmup_source']}).  ",
        f"Hardware: {env['cpu']} ({env['logical_cpus']} logical CPUs, {env['ram_gb']} GB RAM), "
        f"{env['os']}, Python {env['python']}, torch threads {env['torch_threads']}.",
        "",
        f"| System | nDCG@{k} | Recall@{k} | p50 ms | p95 ms | Δ nDCG vs BM25 (95% CI) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    vs = summary.get("vs_baseline", {})
    for name, s in summary["systems"].items():
        d = vs.get(name)
        delta = (f"{d['mean_delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
                 if d else "—")
        lines.append(f"| {name} | {s[f'ndcg@{k}']:.4f} | {s[f'recall@{k}']:.4f} | "
                     f"{s['latency_ms']['p50']:.2f} | {s['latency_ms']['p95']:.2f} | {delta} |")
    ann = summary.get("ann_vs_exact")
    if ann:
        depth = ann["depth"]
        r_depth = ann[f"neighbor_recall@{depth}"]
        vs_ms = ann["vector_search_ms"]
        lines += ["", "ANN neighbour recall vs exact (same query vectors): "
                      f"@10 = {ann['neighbor_recall@10']:.4f}, @{depth} = {r_depth:.4f}; "
                      f"vector-search-only p50: exact {vs_ms['exact']['p50']:.3f} ms, "
                      f"ScaNN {vs_ms['scann']['p50']:.3f} ms."]
    return "\n".join(lines) + "\n"
