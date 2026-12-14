import math

import numpy as np
import pytest

from hybridsearch.analysis import s_stem, tokenize
from hybridsearch.bm25 import BM25Index, BM25Params
from hybridsearch.ranking import tie_rank_for, top_k

# Hand-calculated fixture --------------------------------------------------
#   d1 "cat cat dog"  -> len 3      d2 "dog bird" -> len 2      d3 "fish" -> len 1
#   N = 3, avgdl = (3 + 2 + 1) / 3 = 2
#   k1 = 1.2, b = 0.75
#   idf(cat) = ln(1 + (3-1+0.5)/(1+0.5)) = ln(8/3)
#   idf(dog) = ln(1 + (3-2+0.5)/(2+0.5)) = ln(1.6)
#   d1/cat: tf=2, K = 1.2*(0.25 + 0.75*3/2) = 1.65 -> 2*2.2/(2+1.65) = 4.4/3.65
#   d1/dog: tf=1                            ->   2.2/(1+1.65) = 2.2/2.65
#   d2/dog: tf=1, K = 1.2*(0.25 + 0.75*2/2) = 1.2  -> 2.2/2.2 = 1
FIXTURE = [("d1", "cat cat dog"), ("d2", "dog bird"), ("d3", "fish")]
PARAMS = BM25Params(k1=1.2, b=0.75)
EXPECTED_D1 = math.log(8 / 3) * 4.4 / 3.65 + math.log(1.6) * 2.2 / 2.65  # 1.57256...
EXPECTED_D2 = math.log(1.6) * 1.0  # 0.47000...


@pytest.fixture
def index():
    return BM25Index.build(FIXTURE)


def test_hand_calculated_scores(index):
    assert index.avgdl == 2.0
    assert index.df("cat") == 1 and index.df("dog") == 2 and index.df("zebra") == 0
    hits = index.search("cat dog", k=10, params=PARAMS)
    assert [h[0] for h in hits] == ["d1", "d2"]  # d3 matches nothing -> not returned
    assert hits[0][1] == pytest.approx(EXPECTED_D1, rel=1e-12)
    assert hits[1][1] == pytest.approx(EXPECTED_D2, rel=1e-12)
    assert hits[0][1] == pytest.approx(1.57256, abs=1e-5)
    assert hits[1][1] == pytest.approx(0.47000, abs=1e-5)


def test_explain_matches_score(index):
    exp = index.explain("cat dog", "d1", PARAMS)
    assert exp["score"] == pytest.approx(EXPECTED_D1)
    by_term = {t["term"]: t for t in exp["terms"]}
    assert by_term["cat"]["tf"] == 2 and by_term["dog"]["df"] == 2


def test_repeated_query_term_counts_twice(index):
    once = index.search("cat", params=PARAMS)[0][1]
    twice = index.search("cat cat", params=PARAMS)[0][1]
    assert twice == pytest.approx(2 * once)


def test_empty_inputs():
    empty = BM25Index.build([])
    assert empty.num_docs == 0 and empty.search("anything") == []
    idx = BM25Index.build([("a", ""), ("b", "")])  # all docs empty
    assert idx.search("x") == []
    idx = BM25Index.build(FIXTURE)
    assert idx.search("") == []
    assert idx.search("the of and") == []  # stopwords only
    assert idx.search("unknownterm") == []
    assert idx.search("cat", k=0) == []


def test_duplicate_and_bad_ids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        BM25Index.build([("a", "x"), ("a", "y")])
    with pytest.raises(ValueError):
        BM25Index.build([("", "x")])


def test_deterministic_ties_independent_of_insertion_order():
    docs = [("z9", "apple"), ("a1", "apple"), ("m5", "apple"), ("b2", "pear")]
    expected = ["a1", "m5", "z9"]
    for perm in (docs, docs[::-1], [docs[2], docs[0], docs[3], docs[1]]):
        hits = BM25Index.build(perm).search("apple", k=3)
        assert [h[0] for h in hits] == expected
        assert len({h[1] for h in hits}) == 1
    # Tie at the k cut-off: smallest IDs win.
    assert [h[0] for h in BM25Index.build(docs).search("apple", k=2)] == ["a1", "m5"]


def test_save_reload_roundtrip(tmp_path, index):
    index.save(tmp_path / "bm25")
    loaded = BM25Index.load(tmp_path / "bm25")
    assert loaded.doc_ids == index.doc_ids
    assert loaded.search("cat dog", params=PARAMS) == index.search("cat dog", params=PARAMS)


def test_load_rejects_tampered_ids(tmp_path, index):
    index.save(tmp_path / "bm25")
    (tmp_path / "bm25" / "doc_ids.json").write_text('["x","y","z"]', encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        BM25Index.load(tmp_path / "bm25")


def test_invalid_params():
    with pytest.raises(ValueError):
        BM25Params(k1=-1)
    with pytest.raises(ValueError):
        BM25Params(b=1.5)


def test_tokenizer():
    assert tokenize("The Cats and the STUDIES of COVID-19!") == ["cat", "study", "covid", "19"]
    assert tokenize("") == []
    assert s_stem("gas") == "gas" and s_stem("glasses") == "glasse" and s_stem("virus") == "virus"
    assert tokenize("Café naïve") == ["café", "naïve"]


def test_top_k_helper():
    scores = np.array([1.0, 3.0, 3.0, 2.0])
    tie = tie_rank_for(["d", "c", "b", "a"])
    assert top_k(scores, np.arange(4), 2, tie).tolist() == [2, 1]  # "b" < "c"
    assert top_k(scores, np.arange(4), 10, tie).tolist() == [2, 1, 3, 0]
    assert top_k(scores, np.array([], dtype=np.int64), 3, tie).size == 0
