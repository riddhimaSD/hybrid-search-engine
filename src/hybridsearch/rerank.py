"""LambdaMART learning-to-rank reranker (LightGBM ``lambdarank`` objective).

Features are deliberately few and explainable (see ``FEATURE_NAMES``). Per-hit
explanations use LightGBM's exact TreeSHAP contributions (``pred_contrib``),
so the demo can say *which* feature moved a document up or down.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURE_NAMES = [
    "bm25_score",      # BM25 score of the doc for the query (0 if no term matches)
    "dense_score",     # cosine similarity of query and doc embeddings
    "bm25_rank",       # 1-based rank in BM25 candidate list (depth+1 if absent)
    "dense_rank",      # 1-based rank in dense candidate list (depth+1 if absent)
    "rrf_score",       # reciprocal-rank-fusion score
    "query_coverage",  # fraction of distinct query terms present in the doc
    "doc_length",      # doc length in analysed tokens
    "query_terms",     # distinct analysed query terms (query-level context)
]
FORMAT_VERSION = 1


@dataclass(frozen=True)
class LambdaMARTParams:
    num_leaves: int = 15
    learning_rate: float = 0.05
    num_boost_round: int = 500
    min_data_in_leaf: int = 50
    feature_fraction: float = 1.0
    lambda_l2: float = 1.0
    early_stopping_rounds: int = 50
    seed: int = 13

    def lgb_params(self) -> dict:
        return {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [10],
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_data_in_leaf": self.min_data_in_leaf,
            "feature_fraction": self.feature_fraction,
            "lambda_l2": self.lambda_l2,
            "seed": self.seed,
            "deterministic": True,
            "force_row_wise": True,
            "num_threads": 1,
            "verbosity": -1,
        }


class Reranker:
    def __init__(self, booster, manifest: dict) -> None:
        self.booster = booster
        self.manifest = manifest

    def predict(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return np.empty(0)
        return self.booster.predict(x, num_threads=1)

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """(n, F+1) SHAP values; last column is the expected value (bias)."""
        return self.booster.predict(x, pred_contrib=True, num_threads=1)

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(d / "model.txt"))
        (d / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> Reranker:
        import lightgbm as lgb

        d = Path(directory)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{d}: reranker format mismatch")
        if manifest.get("features") != FEATURE_NAMES:
            raise ValueError(f"{d}: reranker trained with features {manifest.get('features')}")
        return cls(lgb.Booster(model_file=str(d / "model.txt")), manifest)


def train_lambdamart(
    x_train: np.ndarray, y_train: np.ndarray, groups_train: Sequence[int],
    x_val: np.ndarray, y_val: np.ndarray, groups_val: Sequence[int],
    params: LambdaMARTParams = LambdaMARTParams(), manifest_extra: dict | None = None,
) -> tuple[Reranker, dict]:
    import lightgbm as lgb

    if sum(groups_train) != len(y_train) or sum(groups_val) != len(y_val):
        raise ValueError("group sizes must sum to the number of rows")
    dtrain = lgb.Dataset(x_train, y_train, group=list(groups_train),
                         feature_name=FEATURE_NAMES, free_raw_data=False)
    dval = lgb.Dataset(x_val, y_val, group=list(groups_val), reference=dtrain,
                       feature_name=FEATURE_NAMES, free_raw_data=False)
    evals: dict = {}
    booster = lgb.train(
        params.lgb_params(), dtrain, num_boost_round=params.num_boost_round,
        valid_sets=[dtrain, dval], valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(params.early_stopping_rounds, verbose=False),
                   lgb.record_evaluation(evals)],
    )
    importance = dict(zip(FEATURE_NAMES,
                          booster.feature_importance("gain").round(3).tolist(), strict=True))
    report = {
        "best_iteration": booster.best_iteration,
        "train_ndcg@10_at_best": evals["train"]["ndcg@10"][booster.best_iteration - 1],
        "val_ndcg@10_at_best": evals["val"]["ndcg@10"][booster.best_iteration - 1],
        "gain_importance": importance,
        "params": params.lgb_params() | {"num_boost_round": params.num_boost_round,
                                         "early_stopping_rounds": params.early_stopping_rounds},
    }
    manifest = {"format_version": FORMAT_VERSION, "features": FEATURE_NAMES,
                "training": report, **(manifest_extra or {})}
    booster.free_dataset()
    return Reranker(booster, manifest), report
