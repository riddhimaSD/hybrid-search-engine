"""Inverted index and Okapi BM25, implemented from scratch with NumPy.

Layout (compressed-sparse-row style):
    vocab        sorted list of terms; term -> term_id by position
    offsets      int64[V+1]; postings of term t live in [offsets[t], offsets[t+1])
    post_docs    int32[P]  internal doc IDs, ascending within each term
    post_tfs     int32[P]  term frequency of the term in that doc
    doc_lens     int32[N]  number of tokens per doc (after analysis)

Scoring (Lucene/BM25 variant with a non-negative IDF):
    idf(t)       = ln(1 + (N - df + 0.5) / (df + 0.5))
    score(q, d)  = sum_{t in q} qtf(t) * idf(t) * tf * (k1 + 1)
                                   / (tf + k1 * (1 - b + b * dl / avgdl))
Repeated query terms count once per occurrence (``qtf``), the same as summing
one clause per query token.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import TOKENIZER_VERSION, tokenize
from .corpus import doc_ids_fingerprint, validate_doc_ids
from .ranking import tie_rank_for, top_k

FORMAT_VERSION = 1


@dataclass(frozen=True)
class BM25Params:
    k1: float = 0.9
    b: float = 0.4

    def __post_init__(self) -> None:
        if self.k1 < 0 or not 0.0 <= self.b <= 1.0:
            raise ValueError(f"invalid BM25 params k1={self.k1} b={self.b}")


@dataclass
class TermScores:
    """Full score vector for one query (indexed by internal doc ID)."""

    scores: np.ndarray  # float64[N]
    matched_terms: np.ndarray  # int32[N]: number of distinct query terms present
    num_query_terms: int  # distinct analysed query terms (including OOV ones)

    @property
    def candidates(self) -> np.ndarray:
        return np.flatnonzero(self.matched_terms)


class BM25Index:
    def __init__(
        self,
        doc_ids: list[str],
        doc_lens: np.ndarray,
        vocab: list[str],
        offsets: np.ndarray,
        post_docs: np.ndarray,
        post_tfs: np.ndarray,
    ) -> None:
        self.doc_ids = doc_ids
        self.doc_lens = doc_lens.astype(np.int32, copy=False)
        self.vocab = vocab
        self.term_to_id = {t: i for i, t in enumerate(vocab)}
        self.offsets = offsets.astype(np.int64, copy=False)
        self.post_docs = post_docs.astype(np.int32, copy=False)
        self.post_tfs = post_tfs.astype(np.int32, copy=False)
        self.doc_index = {d: i for i, d in enumerate(doc_ids)}
        self.tie_rank = tie_rank_for(doc_ids)
        n = len(doc_ids)
        self.avgdl = float(self.doc_lens.mean()) if n else 0.0

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, docs: Iterable[tuple[str, str]]) -> BM25Index:
        """Build from (doc_id, text) pairs. Docs may have empty text."""
        doc_ids: list[str] = []
        doc_lens: list[int] = []
        term_postings: dict[str, list[tuple[int, int]]] = {}
        for internal, (doc_id, text) in enumerate(docs):
            doc_ids.append(doc_id)
            tokens = tokenize(text)
            doc_lens.append(len(tokens))
            for term, tf in Counter(tokens).items():
                term_postings.setdefault(term, []).append((internal, tf))
        validate_doc_ids(doc_ids)

        vocab = sorted(term_postings)
        offsets = np.zeros(len(vocab) + 1, dtype=np.int64)
        for i, term in enumerate(vocab):
            offsets[i + 1] = offsets[i] + len(term_postings[term])
        total = int(offsets[-1])
        post_docs = np.empty(total, dtype=np.int32)
        post_tfs = np.empty(total, dtype=np.int32)
        for i, term in enumerate(vocab):
            plist = term_postings[term]  # already ascending by internal doc ID
            lo, hi = offsets[i], offsets[i + 1]
            post_docs[lo:hi] = [p[0] for p in plist]
            post_tfs[lo:hi] = [p[1] for p in plist]
        lens = np.asarray(doc_lens, dtype=np.int32)
        return cls(doc_ids, lens, vocab, offsets, post_docs, post_tfs)

    # ------------------------------------------------------------ statistics
    @property
    def num_docs(self) -> int:
        return len(self.doc_ids)

    def df(self, term: str) -> int:
        tid = self.term_to_id.get(term)
        return 0 if tid is None else int(self.offsets[tid + 1] - self.offsets[tid])

    def idf(self, term: str) -> float:
        n, df = self.num_docs, self.df(term)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def postings(self, term: str) -> tuple[np.ndarray, np.ndarray]:
        tid = self.term_to_id.get(term)
        if tid is None:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        lo, hi = self.offsets[tid], self.offsets[tid + 1]
        return self.post_docs[lo:hi], self.post_tfs[lo:hi]

    # --------------------------------------------------------------- scoring
    def score_query(self, query: str, params: BM25Params = BM25Params()) -> TermScores:
        qtf = Counter(tokenize(query))
        n = self.num_docs
        scores = np.zeros(n, dtype=np.float64)
        matched = np.zeros(n, dtype=np.int32)
        if n == 0 or not qtf or self.avgdl == 0.0:
            return TermScores(scores, matched, len(qtf))
        k1, b = params.k1, params.b
        # Iterate terms in sorted order so float summation order is fixed.
        for term in sorted(qtf):
            docs, tfs = self.postings(term)
            if docs.size == 0:
                continue
            tf = tfs.astype(np.float64)
            dl = self.doc_lens[docs].astype(np.float64)
            norm = tf + k1 * (1.0 - b + b * dl / self.avgdl)
            scores[docs] += qtf[term] * self.idf(term) * tf * (k1 + 1.0) / norm
            matched[docs] += 1
        return TermScores(scores, matched, len(qtf))

    def search(
        self, query: str, k: int = 10, params: BM25Params = BM25Params()
    ) -> list[tuple[str, float]]:
        ts = self.score_query(query, params)
        top = top_k(ts.scores, ts.candidates, k, self.tie_rank)
        return [(self.doc_ids[i], float(ts.scores[i])) for i in top]

    def explain(
        self, query: str, doc_id: str, params: BM25Params = BM25Params()
    ) -> dict:
        """Per-term breakdown of one document's BM25 score."""
        internal = self.doc_index[doc_id]
        dl = int(self.doc_lens[internal])
        terms = []
        total = 0.0
        for term, q in sorted(Counter(tokenize(query)).items()):
            docs, tfs = self.postings(term)
            pos = np.searchsorted(docs, internal)
            tf = int(tfs[pos]) if pos < docs.size and docs[pos] == internal else 0
            idf = self.idf(term)
            contrib = 0.0
            if tf:
                norm = tf + params.k1 * (1 - params.b + params.b * dl / self.avgdl)
                contrib = q * idf * tf * (params.k1 + 1) / norm
            total += contrib
            terms.append({"term": term, "qtf": q, "tf": tf, "df": self.df(term),
                          "idf": idf, "contribution": contrib})
        return {"doc_len": dl, "avgdl": self.avgdl, "terms": terms, "score": total}

    # ----------------------------------------------------------- persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez(
            d / "arrays.npz",
            doc_lens=self.doc_lens,
            offsets=self.offsets,
            post_docs=self.post_docs,
            post_tfs=self.post_tfs,
        )
        (d / "vocab.json").write_text(json.dumps(self.vocab), encoding="utf-8")
        (d / "doc_ids.json").write_text(json.dumps(self.doc_ids), encoding="utf-8")
        manifest = {
            "kind": "bm25",
            "format_version": FORMAT_VERSION,
            "tokenizer": TOKENIZER_VERSION,
            "num_docs": self.num_docs,
            "num_terms": len(self.vocab),
            "num_postings": int(self.post_docs.size),
            "avgdl": self.avgdl,
            "doc_ids_sha256": doc_ids_fingerprint(self.doc_ids),
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> BM25Index:
        d = Path(directory)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("kind") != "bm25" or manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{d}: not a BM25 index of format {FORMAT_VERSION}: {manifest}")
        if manifest.get("tokenizer") != TOKENIZER_VERSION:
            raise ValueError(
                f"{d}: index built with tokenizer {manifest.get('tokenizer')!r}, "
                f"code uses {TOKENIZER_VERSION!r}; rebuild the index"
            )
        doc_ids = json.loads((d / "doc_ids.json").read_text(encoding="utf-8"))
        if doc_ids_fingerprint(doc_ids) != manifest["doc_ids_sha256"]:
            raise ValueError(f"{d}: doc_ids.json does not match manifest fingerprint")
        vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        with np.load(d / "arrays.npz") as z:
            return cls(doc_ids, z["doc_lens"], vocab, z["offsets"], z["post_docs"], z["post_tfs"])


def params_dict(p: BM25Params) -> dict:
    return asdict(p)
