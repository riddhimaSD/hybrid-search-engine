"""Ranking metrics, matching trec_eval / pytrec_eval conventions used by BEIR.

nDCG@k uses linear gain (rel / log2(rank + 1)); the ideal DCG is computed from
*all* judged relevance grades of the query. Recall@k = relevant retrieved in
the top k / total relevant. Documents judged 0 are non-relevant.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    ideal = dcg(sorted((r for r in qrels.values() if r > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([max(qrels.get(d, 0), 0) for d in ranked[:k]]) / ideal


def recall_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    relevant = {d for d, r in qrels.items() if r > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile (numpy default)."""
    return float(np.percentile(np.asarray(values, dtype=np.float64), p)) if values else float("nan")
