import math

import numpy as np
import pytest

from hybridsearch.experiments import paired_bootstrap
from hybridsearch.fusion import reciprocal_rank_fusion
from hybridsearch.metrics import ndcg_at_k, percentile, recall_at_k


def test_rrf_basic_and_missing_results():
    fused = reciprocal_rank_fusion({"bm25": ["a", "b", "c"], "dense": ["c", "d"]}, k=60)
    scores = {h.doc_id: h.score for h in fused}
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["c"] == pytest.approx(1 / 63 + 1 / 61)  # in both lists
    assert scores["d"] == pytest.approx(1 / 62)          # only in dense
    # b (bm25 rank 2) and d (dense rank 2) tie at 1/62 -> broken by doc ID.
    assert scores["b"] == scores["d"]
    assert [h.doc_id for h in fused] == ["c", "a", "b", "d"]
    by_id = {h.doc_id: h for h in fused}
    assert by_id["d"].ranks == {"bm25": None, "dense": 2}
    assert by_id["c"].ranks == {"bm25": 3, "dense": 1}


def test_rrf_one_list_empty_or_all_empty():
    fused = reciprocal_rank_fusion({"bm25": [], "dense": ["x", "y"]})
    assert [h.doc_id for h in fused] == ["x", "y"]
    assert reciprocal_rank_fusion({"bm25": [], "dense": []}) == []
    assert reciprocal_rank_fusion({}) == []


def test_rrf_ties_broken_by_doc_id():
    # "b" is rank 1 in list A, "a" is rank 1 in list B -> identical scores.
    fused = reciprocal_rank_fusion({"A": ["b", "a"], "B": ["a", "b"]})
    assert fused[0].score == fused[1].score
    assert [h.doc_id for h in fused] == ["a", "b"]
    # Source order must not matter.
    fused2 = reciprocal_rank_fusion({"B": ["a", "b"], "A": ["b", "a"]})
    assert [(h.doc_id, h.score) for h in fused] == [(h.doc_id, h.score) for h in fused2]


def test_rrf_duplicates_weights_limit_and_validation():
    fused = reciprocal_rank_fusion({"A": ["a", "a", "b"]})
    assert {h.doc_id: h.ranks["A"] for h in fused} == {"a": 1, "b": 3}
    w = reciprocal_rank_fusion({"A": ["a"], "B": ["b"]}, k=1, weights={"B": 3.0})
    assert [h.doc_id for h in w] == ["b", "a"] and w[0].score == pytest.approx(1.5)
    assert len(reciprocal_rank_fusion({"A": list("abcdef")}, limit=2)) == 2
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"A": ["a"]}, k=0)


def test_ndcg_hand_calculated():
    qrels = {"d1": 1, "d2": 2, "d9": 1}
    # ranked: d2 (rel 2) at 1, d5 (0) at 2, d1 (1) at 3
    dcg = 2 / math.log2(2) + 0 + 1 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(["d2", "d5", "d1"], qrels, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["d2", "d1", "d9"], qrels, 10) == pytest.approx(1.0)
    assert ndcg_at_k([], qrels, 10) == 0.0
    assert ndcg_at_k(["x"], {"x": 0}, 10) == 0.0  # no relevant docs
    # cut-off respected
    assert ndcg_at_k(["d5", "d2"], qrels, 1) == 0.0


def test_recall():
    qrels = {"a": 1, "b": 1, "c": 0}
    assert recall_at_k(["a", "c", "x"], qrels, 10) == 0.5
    assert recall_at_k(["x", "a"], qrels, 1) == 0.0
    assert recall_at_k(["a"], {}, 10) == 0.0


def test_percentile_and_bootstrap():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert math.isnan(percentile([], 50))
    a = np.zeros(50)
    b = np.full(50, 0.1)
    r = paired_bootstrap(a, b, n=1000)
    assert r["mean_delta"] == pytest.approx(0.1) and r["ci95"][0] == pytest.approx(0.1)
    assert r["p_delta_le_0"] == 0.0
