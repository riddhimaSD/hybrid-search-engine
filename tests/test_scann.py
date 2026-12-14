"""ScaNN tests. Skipped where ScaNN is not installed (e.g. native Windows);
run on Linux CI with ``pip install scann``."""

import numpy as np
import pytest

pytest.importorskip("scann")

from hybridsearch.dense import (  # noqa: E402
    DenseStore,
    ExactDenseSearcher,
    ScannConfig,
    ScannSearcher,
)


def _clustered(n=2000, d=32, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(20, d))
    x = centers[rng.integers(0, 20, n)] + 0.3 * rng.normal(size=(n, d))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32)


def test_scann_recall_against_exact_and_reload(tmp_path):
    emb = _clustered()
    ids = [f"doc{i:05d}" for i in range(len(emb))]
    store = DenseStore(ids, emb, "synthetic")
    # ScaNN's k-means tree training is not seeded, so recall varies slightly
    # between builds. Search half the leaves: this test checks the wrapper
    # (ID mapping, exact re-scoring, ties, persistence), not ScaNN's tuning.
    scann = ScannSearcher.build(store, ScannConfig(num_leaves=16, num_leaves_to_search=8))
    assert scann.config.mode == "tree_ah"
    exact = ExactDenseSearcher(store)
    queries = _clustered(50, seed=1)
    recalls = []
    for q in queries:
        e_ids, _ = exact.search(q, 10)
        s_ids, s_scores = scann.search(q, 10)
        assert np.allclose(s_scores, emb[s_ids] @ q, atol=1e-5)  # reordered = exact scores
        recalls.append(len(set(e_ids) & set(s_ids)) / 10)
    assert np.mean(recalls) >= 0.9

    scann.save(tmp_path / "scann")
    reloaded = ScannSearcher.load(tmp_path / "scann", store)
    assert reloaded.backend == "scann"
    assert list(reloaded.search(queries[0], 10)[0]) == list(scann.search(queries[0], 10)[0])

    other = DenseStore(ids[::-1], emb, "synthetic")
    with pytest.raises(ValueError, match="different corpus"):
        ScannSearcher.load(tmp_path / "scann", other)


def test_scann_tiny_corpus_clamps_config():
    emb = _clustered(5, d=8)
    store = DenseStore([f"d{i}" for i in range(5)], emb, "synthetic")
    s = ScannSearcher.build(store)  # too small for tree + AH
    assert s.config.mode == "brute_force"
    ids, _ = s.search(emb[0], 10)
    assert len(ids) == 5
