"""Reciprocal rank fusion (Cormack, Clarke & Buettcher, SIGIR 2009).

    rrf(d) = sum_s  w_s / (k + rank_s(d))      rank is 1-based

A document missing from a list simply gets no contribution from it. Only
ranks are used, so BM25 scores (unbounded) and cosine similarities ([-1, 1])
never need to be calibrated against each other.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass
class FusedHit:
    doc_id: str
    score: float
    ranks: dict[str, int | None] = field(default_factory=dict)


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]],
    k: float = 60.0,
    weights: Mapping[str, float] | None = None,
    limit: int | None = None,
) -> list[FusedHit]:
    """Fuse ranked ID lists. Returns hits ordered by (-score, doc_id).

    Duplicate IDs inside one list keep their first (best) rank. Sources are
    accumulated in sorted-name order so floating-point sums are reproducible.
    """
    if k <= 0:
        raise ValueError("RRF k must be positive")
    weights = dict(weights or {})
    sources = sorted(rankings)
    ranks: dict[str, dict[str, int]] = {}
    for src in sources:
        seen: set[str] = set()
        for pos, doc_id in enumerate(rankings[src], 1):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            ranks.setdefault(doc_id, {})[src] = pos
    hits = []
    for doc_id, per_src in ranks.items():
        score = 0.0
        for src in sources:
            if src in per_src:
                score += weights.get(src, 1.0) / (k + per_src[src])
        hits.append(FusedHit(doc_id, score, {s: per_src.get(s) for s in sources}))
    hits.sort(key=lambda h: (-h.score, h.doc_id))
    return hits if limit is None else hits[:limit]
