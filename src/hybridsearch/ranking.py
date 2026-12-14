"""Deterministic top-k selection shared by every retriever.

Ordering contract used everywhere in this project: higher score first; equal
scores are broken by the *external* document ID in ascending string order.
That makes results independent of insertion order, hash seeds and
``argpartition`` internals.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def tie_rank_for(doc_ids: Sequence[str]) -> np.ndarray:
    """rank[i] = position of doc_ids[i] when all IDs are sorted as strings."""
    order = sorted(range(len(doc_ids)), key=doc_ids.__getitem__)
    rank = np.empty(len(doc_ids), dtype=np.int64)
    rank[order] = np.arange(len(doc_ids), dtype=np.int64)
    return rank


def top_k(
    scores: np.ndarray, candidates: np.ndarray, k: int, tie_rank: np.ndarray
) -> np.ndarray:
    """Return up to ``k`` internal IDs from ``candidates`` ordered by
    (-score, tie_rank).

    ``scores`` is indexed by internal ID. Uses ``np.partition`` to find the
    k-th best score, keeps *every* candidate at or above it (so ties at the
    cut-off are resolved by ID, not by partition order), then sorts that small
    set exactly.
    """
    candidates = np.asarray(candidates, dtype=np.int64)
    if k <= 0 or candidates.size == 0:
        return np.empty(0, dtype=np.int64)
    cand_scores = scores[candidates]
    if candidates.size > k:
        kth_best = np.partition(cand_scores, candidates.size - k)[candidates.size - k]
        keep = cand_scores >= kth_best
        candidates, cand_scores = candidates[keep], cand_scores[keep]
    order = np.lexsort((tie_rank[candidates], -cand_scores))
    return candidates[order[:k]]
