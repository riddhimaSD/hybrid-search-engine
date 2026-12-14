import numpy as np
import pytest

from hybridsearch.dense import (
    DenseStore,
    ExactDenseSearcher,
    HashingEncoder,
    ScannSearcher,
    ScannUnavailableError,
    ann_recall,
    scann_available,
)

DOCS = ["d3", "d1", "d2", "d4"]
TEXTS = ["heart disease risk", "cancer cell growth", "heart attack", "cancer tumour growth"]


@pytest.fixture
def store():
    enc = HashingEncoder(dim=32)
    return DenseStore(DOCS, enc.encode(TEXTS), enc.name)


def test_hashing_encoder_is_deterministic_and_normalised():
    enc = HashingEncoder(dim=32)
    a, b = enc.encode(["heart disease"]), enc.encode(["heart disease"])
    assert np.array_equal(a, b)
    assert np.linalg.norm(a[0]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(enc.encode([""]) == 0)  # empty text -> zero vector, no NaN
    assert enc.encode([]).shape == (0, 32)


def test_exact_search_matches_bruteforce(store):
    q = HashingEncoder(dim=32).encode(["heart"])[0]
    ids, scores = ExactDenseSearcher(store).search(q, 4)
    brute = store.embeddings @ q
    assert np.allclose(scores, brute[ids])
    assert list(scores) == sorted(scores, reverse=True)


def test_exact_search_ties_by_doc_id():
    emb = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (3, 1))
    st = DenseStore(["c", "a", "b"], emb, "x")
    ids, _ = ExactDenseSearcher(st).search(np.array([1.0, 0.0], dtype=np.float32), 2)
    assert [st.doc_ids[i] for i in ids] == ["a", "b"]


def test_save_reload_and_compatibility_checks(tmp_path, store):
    store.save(tmp_path / "dense")
    loaded = DenseStore.load(tmp_path / "dense", DOCS, expected_encoder=store.encoder_name)
    assert np.array_equal(loaded.embeddings, store.embeddings)
    with pytest.raises(ValueError, match="different corpus"):
        DenseStore.load(tmp_path / "dense", DOCS[::-1])
    with pytest.raises(ValueError, match="encoder"):
        DenseStore.load(tmp_path / "dense", DOCS, expected_encoder="some-other-model")


def test_ann_recall_helper():
    assert ann_recall([1, 2, 3], [1, 2, 4]) == pytest.approx(2 / 3)
    assert ann_recall([], []) == 1.0


@pytest.mark.skipif(scann_available(), reason="ScaNN installed; tested in test_scann.py")
def test_scann_unavailable_raises_instead_of_falling_back(store):
    with pytest.raises(ScannUnavailableError, match="Linux"):
        ScannSearcher.build(store)
