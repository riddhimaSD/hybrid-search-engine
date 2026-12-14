"""Minimal local demo: side-by-side rankings + a "why did this move?" inspector.

Standard library HTTP server only; binds to 127.0.0.1 by default. Not a
production server (single process, requests serialised with a lock).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..analysis import tokenize
from ..pipeline import Searcher
from ..rerank import FEATURE_NAMES

EXAMPLES = [
    {"label": "Exact keyword", "query": "Ivermectin is used to treat onchocerciasis.",
     "note": "Rare drug/disease names: BM25 nails it, the dense model misses it."},
    {"label": "Paraphrase", "query": "The treatment of cancer patients with co-IR blockade "
                                     "does not cause any adverse autoimmune events.",
     "note": "Relevant abstract uses different wording: dense finds it, BM25 does not."},
    {"label": "Failure case", "query": "Suboptimal nutrition is not predictive of chronic disease",
     "note": "Every mode scores nDCG@10 = 0 on this test query."},
]


def _full_rank(scores: np.ndarray, tie_rank: np.ndarray, i: int, matched=None) -> int | None:
    """1-based rank of doc i among all docs under the (-score, doc_id) contract."""
    if matched is not None and not matched[i]:
        return None
    s = scores[i]
    pool = matched if matched is not None else np.ones_like(scores, dtype=bool)
    higher = np.count_nonzero(pool & (scores > s))
    ties_before = np.count_nonzero(pool & (scores == s) & (tie_rank < tie_rank[i]))
    return int(higher + ties_before + 1)


def compare(searcher: Searcher, query: str, backend: str = "exact", k: int = 10) -> dict:
    modes = ["bm25", "dense", "hybrid"] + (["rerank"] if searcher.reranker else [])
    results = {m: searcher.search(query, m, backend, k) for m in modes}
    cfg = searcher.config
    ts = searcher.bm25.score_query(query, cfg.bm25_params)
    qv = searcher.encode_query(query)
    dense_all = searcher.store.embeddings @ qv
    cand = searcher.candidates(query, backend, qvec=qv)
    tie = searcher.bm25.tie_rank
    fused_pos = {int(i): j for j, i in enumerate(cand.ids)}
    rr_rank, contrib, feats = {}, None, cand.features()
    if searcher.reranker is not None and cand.ids.size:
        preds = searcher.reranker.predict(feats)
        contrib = searcher.reranker.contributions(feats)
        order = np.lexsort((tie[cand.ids], -preds))
        rr_rank = {int(cand.ids[j]): r for r, j in enumerate(order, 1)}

    shown = {h.doc_id for r in results.values() for h in r.hits}
    docs = {}
    for doc_id in shown:
        i = searcher.bm25.doc_index[doc_id]
        d = searcher.doc(doc_id)
        j = fused_pos.get(i)
        entry = {
            "title": d["title"], "text": d["text"][:700],
            "ranks": {
                "bm25": _full_rank(ts.scores, tie, i, ts.matched_terms > 0),
                "dense": _full_rank(dense_all, tie, i),
                "hybrid": (j + 1) if j is not None else None,
                "rerank": rr_rank.get(i),
            },
            "bm25": searcher.bm25.explain(query, doc_id, cfg.bm25_params),
            "dense_score": float(dense_all[i]),
            "in_candidates": j is not None,
        }
        if j is not None:
            br, dr = int(cand.bm25_rank[j]), int(cand.dense_rank[j])
            entry["rrf"] = {
                "k": cfg.rrf_k, "depth": cfg.depth,
                "bm25_rank": br if br <= cfg.depth else None,
                "dense_rank": dr if dr <= cfg.depth else None,
                "bm25_part": 1 / (cfg.rrf_k + br) if br <= cfg.depth else 0.0,
                "dense_part": 1 / (cfg.rrf_k + dr) if dr <= cfg.depth else 0.0,
                "score": float(cand.rrf[j]),
            }
            if contrib is not None:
                entry["rerank"] = {
                    "bias": float(contrib[j, -1]), "score": float(contrib[j].sum()),
                    "features": [{"name": n, "value": float(feats[j, f]),
                                  "contribution": float(contrib[j, f])}
                                 for f, n in enumerate(FEATURE_NAMES)],
                }
        docs[doc_id] = entry
    return {
        "query": query, "backend": backend, "config": {"rrf_k": cfg.rrf_k, "depth": cfg.depth,
                                                      "k1": cfg.bm25_k1, "b": cfg.bm25_b},
        "analysed_terms": sorted(set(tokenize(query))),
        "modes": {m: {"timings_ms": r.timings_ms,
                      "hits": [{"rank": h.rank, "doc_id": h.doc_id, "score": h.score}
                               for h in r.hits]} for m, r in results.items()},
        "docs": docs,
    }


def serve(searcher: Searcher, backend: str = "exact", host: str = "127.0.0.1",
          port: int = 8765) -> None:
    page = resources.files("hybridsearch.demo").joinpath("index.html").read_bytes()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            url = urlparse(self.path)
            if url.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if url.path == "/api/examples":
                return self._send(200, json.dumps(EXAMPLES).encode(), "application/json")
            if url.path == "/api/search":
                qs = parse_qs(url.query)
                q = (qs.get("q") or [""])[0][:500]
                k = max(1, min(20, int((qs.get("k") or ["10"])[0])))
                with lock:
                    payload = compare(searcher, q, backend, k)
                return self._send(200, json.dumps(payload).encode(), "application/json")
            return self._send(404, b"not found", "text/plain")

        def log_message(self, fmt, *args):
            pass

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"demo on http://{host}:{port}  (backend={backend}, Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
