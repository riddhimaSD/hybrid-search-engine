"""Index building and the online query path.

Index directory layout::

    <index_dir>/
      config.json        search-time settings (BM25 k1/b, RRF k, depth, encoder)
      build_report.json  build timings and on-disk sizes per component
      docstore.jsonl     doc_id/title/text, used only for display
      bm25/              inverted index (bm25.py)
      dense/             embeddings.npy + manifest (dense.py)
      scann/             serialized ScaNN searcher (optional, Linux only)
      reranker/          LightGBM model + manifest (optional)

Modes: ``bm25`` | ``dense`` | ``hybrid`` (BM25 + dense -> RRF) | ``rerank``
(hybrid candidates -> LambdaMART). ``backend`` picks the dense searcher used by
dense/hybrid/rerank: ``exact`` or ``scann``.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .bm25 import BM25Index, BM25Params
from .corpus import Document, load_corpus
from .dense import (
    DenseStore,
    Encoder,
    ExactDenseSearcher,
    ScannConfig,
    ScannSearcher,
    build_dense_store,
    get_encoder,
)
from .fusion import reciprocal_rank_fusion
from .ranking import top_k
from .rerank import FEATURE_NAMES, Reranker

MODES = ("bm25", "dense", "hybrid", "rerank")
BACKENDS = ("exact", "scann")


@dataclass
class SearchConfig:
    bm25_k1: float = 0.9
    bm25_b: float = 0.4
    rrf_k: float = 60.0
    depth: int = 100  # candidates taken from each retriever before fusion
    encoder: str = "minilm"
    scann: dict = field(default_factory=lambda: asdict(ScannConfig()))
    tuned_on: str | None = None

    @property
    def bm25_params(self) -> BM25Params:
        return BM25Params(self.bm25_k1, self.bm25_b)

    def save(self, index_dir: str | Path) -> None:
        Path(index_dir, "config.json").write_text(json.dumps(asdict(self), indent=2),
                                                  encoding="utf-8")

    @classmethod
    def load(cls, index_dir: str | Path) -> SearchConfig:
        return cls(**json.loads(Path(index_dir, "config.json").read_text(encoding="utf-8")))


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


# ------------------------------------------------------------------- build
def build_index(
    docs: list[Document],
    index_dir: str | Path,
    encoder: Encoder | None = None,
    batch_size: int = 64,
    with_scann: bool = False,
    config: SearchConfig | None = None,
    show_progress: bool = False,
) -> dict:
    """Build BM25 (+ dense, + ScaNN) for ``docs``. ``encoder=None`` -> BM25 only."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    config = config or SearchConfig()
    report: dict = {"num_docs": len(docs), "hybridsearch_version": __version__,
                    "platform": platform.platform(), "components": {}}

    with open(index_dir / "docstore.jsonl", "w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps({"_id": d.doc_id, "title": d.title, "text": d.text}) + "\n")

    t0 = time.perf_counter()
    bm25 = BM25Index.build((d.doc_id, d.full_text) for d in docs)
    bm25.save(index_dir / "bm25")
    report["components"]["bm25"] = {
        "build_seconds": time.perf_counter() - t0,
        "bytes": dir_size(index_dir / "bm25"),
        "num_terms": len(bm25.vocab),
        "num_postings": int(bm25.post_docs.size),
    }

    if encoder is not None:
        config.encoder = encoder.name
        store, secs = build_dense_store(bm25.doc_ids, [d.full_text for d in docs], encoder,
                                        batch_size=batch_size, show_progress=show_progress)
        store.save(index_dir / "dense", extra={"batch_size": batch_size,
                                               "encode_seconds": secs})
        report["components"]["dense"] = {
            "build_seconds": secs, "bytes": dir_size(index_dir / "dense"),
            "encoder": encoder.name, "dim": encoder.dim, "batch_size": batch_size,
            "torch_threads": getattr(encoder, "num_threads", None),
        }
        if with_scann:
            report["components"]["scann"] = build_scann(index_dir, store, config)
    config.save(index_dir)
    (index_dir / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_scann(index_dir: str | Path, store: DenseStore, config: SearchConfig) -> dict:
    t0 = time.perf_counter()
    searcher = ScannSearcher.build(store, ScannConfig(**config.scann))
    secs = time.perf_counter() - t0
    searcher.save(Path(index_dir) / "scann")
    return {"build_seconds": secs, "bytes": dir_size(Path(index_dir) / "scann"),
            "config": asdict(searcher.config)}


# ------------------------------------------------------------------ search
@dataclass
class Hit:
    doc_id: str
    rank: int
    score: float
    details: dict


@dataclass
class SearchResult:
    query: str
    mode: str
    backend: str | None
    hits: list[Hit]
    timings_ms: dict


@dataclass
class Candidates:
    """Fused hybrid candidate set for one query, with per-candidate signals."""

    ids: np.ndarray            # internal doc IDs in RRF order
    rrf: np.ndarray
    bm25_rank: np.ndarray      # depth+1 where absent
    dense_rank: np.ndarray     # depth+1 where absent
    bm25_score: np.ndarray
    dense_score: np.ndarray
    coverage: np.ndarray
    doc_len: np.ndarray
    query_terms: int
    timings_ms: dict

    def features(self) -> np.ndarray:
        n = self.ids.size
        x = np.column_stack([
            self.bm25_score, self.dense_score,
            self.bm25_rank.astype(np.float64), self.dense_rank.astype(np.float64),
            self.rrf, self.coverage, self.doc_len.astype(np.float64),
            np.full(n, float(self.query_terms)),
        ]) if n else np.zeros((0, len(FEATURE_NAMES)))
        assert x.shape[1] == len(FEATURE_NAMES)
        return x


def _ms(t0: float, t1: float) -> float:
    return (t1 - t0) * 1000.0


class Searcher:
    def __init__(self, index_dir: str | Path, encoder: Encoder | None = None,
                 load_reranker: bool = True, config: SearchConfig | None = None) -> None:
        self.index_dir = Path(index_dir)
        self.config = config or SearchConfig.load(self.index_dir)
        self.bm25 = BM25Index.load(self.index_dir / "bm25")
        self._encoder = encoder
        self.store: DenseStore | None = None
        if (self.index_dir / "dense").exists():
            expected = encoder.name if encoder else self.config.encoder
            self.store = DenseStore.load(self.index_dir / "dense", self.bm25.doc_ids, expected)
        self._backends: dict = {}
        self.reranker: Reranker | None = None
        if load_reranker and (self.index_dir / "reranker" / "model.txt").exists():
            self.reranker = Reranker.load(self.index_dir / "reranker")
        self._docstore: dict[str, dict] | None = None

    # -- lazy components
    @property
    def encoder(self) -> Encoder:
        if self._encoder is None:
            self._encoder = get_encoder(self.config.encoder)
        return self._encoder

    def backend(self, name: str):
        if name not in BACKENDS:
            raise ValueError(f"unknown backend {name!r}; expected one of {BACKENDS}")
        if self.store is None:
            raise RuntimeError(f"{self.index_dir} has no dense index; rebuild with an encoder")
        if name not in self._backends:
            if name == "exact":
                self._backends[name] = ExactDenseSearcher(self.store)
            else:
                path = self.index_dir / "scann"
                if not path.exists():
                    raise RuntimeError(f"{path} missing; run `hybridsearch add-scann` on Linux")
                self._backends[name] = ScannSearcher.load(path, self.store)
        return self._backends[name]

    def doc(self, doc_id: str) -> dict:
        if self._docstore is None:
            with open(self.index_dir / "docstore.jsonl", encoding="utf-8") as fh:
                self._docstore = {r["_id"]: r for r in map(json.loads, fh)}
        return self._docstore[doc_id]

    def encode_query(self, query: str) -> np.ndarray:
        return self.encoder.encode([query])[0]

    # -- retrieval stages
    def bm25_ranking(self, query: str, depth: int):
        ts = self.bm25.score_query(query, self.config.bm25_params)
        return ts, top_k(ts.scores, ts.candidates, depth, self.bm25.tie_rank)

    def candidates(self, query: str, backend: str = "exact", depth: int | None = None,
                   qvec: np.ndarray | None = None) -> Candidates:
        depth = depth or self.config.depth
        searcher = self.backend(backend)
        t0 = time.perf_counter()
        ts, bm_ids = self.bm25_ranking(query, depth)
        t1 = time.perf_counter()
        if qvec is None:
            qvec = self.encode_query(query)
        t2 = time.perf_counter()
        d_ids, _ = searcher.search(qvec, depth)
        t3 = time.perf_counter()
        doc_ids = self.bm25.doc_ids
        fused = reciprocal_rank_fusion(
            {"bm25": [doc_ids[i] for i in bm_ids], "dense": [doc_ids[i] for i in d_ids]},
            k=self.config.rrf_k,
        )
        ids = np.fromiter((self.bm25.doc_index[h.doc_id] for h in fused), dtype=np.int64,
                          count=len(fused))
        miss = depth + 1
        cand = Candidates(
            ids=ids,
            rrf=np.array([h.score for h in fused], dtype=np.float64),
            bm25_rank=np.array([h.ranks["bm25"] or miss for h in fused], dtype=np.int64),
            dense_rank=np.array([h.ranks["dense"] or miss for h in fused], dtype=np.int64),
            bm25_score=ts.scores[ids],
            dense_score=(self.store.embeddings[ids] @ qvec).astype(np.float64),
            coverage=ts.matched_terms[ids] / max(1, ts.num_query_terms),
            doc_len=self.bm25.doc_lens[ids].astype(np.int64),
            query_terms=ts.num_query_terms,
            timings_ms={},
        )
        t4 = time.perf_counter()
        cand.timings_ms = {"bm25": _ms(t0, t1), "encode": _ms(t1, t2),
                           "dense_search": _ms(t2, t3), "fusion": _ms(t3, t4)}
        return cand

    def search(self, query: str, mode: str = "hybrid", backend: str = "exact",
               k: int = 10) -> SearchResult:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        doc_ids = self.bm25.doc_ids
        t_start = time.perf_counter()
        hits: list[Hit] = []
        if mode == "bm25":
            ts, ids = self.bm25_ranking(query, k)
            timings = {"bm25": _ms(t_start, time.perf_counter())}
            hits = [Hit(doc_ids[i], r, float(ts.scores[i]),
                        {"bm25_rank": r, "bm25_score": float(ts.scores[i])})
                    for r, i in enumerate(ids, 1)]
            backend_used = None
        elif mode == "dense":
            searcher = self.backend(backend)
            qvec = self.encode_query(query)
            t1 = time.perf_counter()
            ids, scores = searcher.search(qvec, k)
            timings = {"encode": _ms(t_start, t1), "dense_search": _ms(t1, time.perf_counter())}
            hits = [Hit(doc_ids[i], r, float(s), {"dense_rank": r, "dense_score": float(s)})
                    for r, (i, s) in enumerate(zip(ids, scores, strict=True), 1)]
            backend_used = backend
        else:
            if mode == "rerank" and self.reranker is None:
                raise RuntimeError("no trained reranker in this index; run train-reranker")
            cand = self.candidates(query, backend)
            timings = dict(cand.timings_ms)
            order = np.arange(cand.ids.size)
            final = cand.rrf
            if mode == "rerank":
                t_r = time.perf_counter()
                final = self.reranker.predict(cand.features())
                order = np.lexsort((self.bm25.tie_rank[cand.ids], -final))
                timings["rerank"] = _ms(t_r, time.perf_counter())
            for r, j in enumerate(order[:k], 1):
                hits.append(Hit(doc_ids[cand.ids[j]], r, float(final[j]), {
                    "fused_rank": int(j) + 1, "rrf_score": float(cand.rrf[j]),
                    "bm25_rank": _rank_or_none(cand.bm25_rank[j], self.config.depth),
                    "dense_rank": _rank_or_none(cand.dense_rank[j], self.config.depth),
                    "bm25_score": float(cand.bm25_score[j]),
                    "dense_score": float(cand.dense_score[j]),
                    **({"rerank_score": float(final[j])} if mode == "rerank" else {}),
                }))
            backend_used = backend
        timings["total"] = _ms(t_start, time.perf_counter())
        return SearchResult(query, mode, backend_used, hits, timings)


def _rank_or_none(rank: int, depth: int) -> int | None:
    return None if rank > depth else int(rank)


def load_docs(corpus_path: str | Path) -> list[Document]:
    return load_corpus(corpus_path)
