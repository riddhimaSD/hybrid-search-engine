import numpy as np
import pytest

pytest.importorskip("lightgbm")

from hybridsearch.rerank import (  # noqa: E402
    FEATURE_NAMES,
    LambdaMARTParams,
    Reranker,
    train_lambdamart,
)


def _synthetic(n_queries, seed):
    """Relevance depends on feature 1 (dense_score) only."""
    rng = np.random.default_rng(seed)
    xs, ys, groups = [], [], []
    for _ in range(n_queries):
        n = 20
        x = rng.random((n, len(FEATURE_NAMES)))
        y = (x[:, 1] > 0.8).astype(int)
        y[np.argmax(x[:, 1])] = 1
        xs.append(x)
        ys.append(y)
        groups.append(n)
    return np.vstack(xs), np.concatenate(ys), groups


def test_lambdamart_learns_signal_is_deterministic_and_reloads(tmp_path):
    xtr, ytr, gtr = _synthetic(120, 0)
    xva, yva, gva = _synthetic(40, 1)
    params = LambdaMARTParams(num_boost_round=50, min_data_in_leaf=5, early_stopping_rounds=10)
    r1, rep = train_lambdamart(xtr, ytr, gtr, xva, yva, gva, params)
    r2, _ = train_lambdamart(xtr, ytr, gtr, xva, yva, gva, params)
    assert rep["val_ndcg@10_at_best"] > 0.9
    assert max(rep["gain_importance"], key=rep["gain_importance"].get) == "dense_score"
    assert np.array_equal(r1.predict(xva), r2.predict(xva))  # deterministic

    contrib = r1.contributions(xva[:5])
    assert contrib.shape == (5, len(FEATURE_NAMES) + 1)
    assert np.allclose(contrib.sum(axis=1), r1.predict(xva[:5]))  # SHAP adds up

    r1.save(tmp_path / "rr")
    r3 = Reranker.load(tmp_path / "rr")
    assert np.allclose(r3.predict(xva), r1.predict(xva))
    assert r3.predict(np.zeros((0, len(FEATURE_NAMES)))).size == 0


def test_group_size_mismatch_rejected():
    x, y, g = _synthetic(3, 0)
    with pytest.raises(ValueError):
        train_lambdamart(x, y, [1, 2], x, y, g)
