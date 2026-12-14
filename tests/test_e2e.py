"""Tiny end-to-end smoke test through the CLI. Offline: uses the test-only
hashing encoder, so no model or dataset download is needed."""

import json

import pytest

from hybridsearch.cli import main
from hybridsearch.data import Dataset, split_train_val
from hybridsearch.pipeline import Searcher

CORPUS = {
    "D01": ("Aspirin and heart attack", "Low dose aspirin reduces myocardial infarction risk."),
    "D02": ("Statins", "Statin therapy lowers LDL cholesterol and cardiovascular events."),
    "D03": ("Tumour growth", "VEGF signalling promotes angiogenesis in tumour growth."),
    "D04": ("Gut microbiome", "Microbiome diversity is associated with obesity."),
    "D05": ("Vitamin D", "Vitamin D supplementation and bone fracture risk in elderly."),
    "D06": ("Sleep", "Sleep deprivation impairs memory consolidation."),
    "D07": ("Empty", ""),
    "D08": ("Exercise", "Aerobic exercise improves insulin sensitivity."),
}
QUERIES = {"q1": "aspirin heart attack", "q2": "cholesterol statin", "q3": "tumour angiogenesis",
           "q4": "obesity microbiome", "q5": "memory and sleep", "q6": "insulin exercise"}
TRAIN = {"q1": "D01", "q2": "D02", "q3": "D03", "q4": "D04"}
TEST = {"q5": "D06", "q6": "D08"}


@pytest.fixture
def tiny(tmp_path):
    ds = tmp_path / "tiny"
    (ds / "qrels").mkdir(parents=True)
    with open(ds / "corpus.jsonl", "w", encoding="utf-8") as fh:
        for i, (t, x) in CORPUS.items():
            fh.write(json.dumps({"_id": i, "title": t, "text": x}) + "\n")
    with open(ds / "queries.jsonl", "w", encoding="utf-8") as fh:
        for q, t in QUERIES.items():
            fh.write(json.dumps({"_id": q, "text": t}) + "\n")
    for name, qrels in (("train", TRAIN), ("test", TEST)):
        with open(ds / "qrels" / f"{name}.tsv", "w", encoding="utf-8") as fh:
            fh.write("query-id\tcorpus-id\tscore\n")
            for q, d in qrels.items():
                fh.write(f"{q}\t{d}\t1\n")
    return ds, tmp_path / "index"


def test_build_query_evaluate_end_to_end(tiny, capsys):
    ds, idx = tiny
    assert main(["build", "--corpus", str(ds / "corpus.jsonl"), "--index-dir", str(idx),
                 "--encoder", "hashing"]) == 0
    report = json.loads((idx / "build_report.json").read_text())
    assert report["num_docs"] == 8 and "dense" in report["components"]
    capsys.readouterr()

    assert main(["query", "aspirin heart attack", "--index-dir", str(idx), "--mode", "bm25",
                 "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["hits"][0]["doc_id"] == "D01"

    for mode in ("dense", "hybrid"):
        assert main(["query", "statin cholesterol", "--index-dir", str(idx), "--mode", mode,
                     "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["hits"][0]["doc_id"] == "D02" and out["backend"] == "exact"

    out_dir = idx.parent / "results"
    assert main(["evaluate", "--index-dir", str(idx), "--dataset-dir", str(ds),
                 "--systems", "bm25,dense-exact,hybrid-exact", "--out-dir", str(out_dir),
                 "--warmup", "1"]) == 0
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["num_queries"] == 2
    assert summary["systems"]["bm25"]["ndcg@10"] == pytest.approx(1.0)
    assert (out_dir / "raw" / "hybrid-exact.jsonl").exists()


def test_reranker_skips_when_too_little_data(tiny, capsys):
    ds, idx = tiny
    main(["build", "--corpus", str(ds / "corpus.jsonl"), "--index-dir", str(idx),
          "--encoder", "hashing"])
    out = idx.parent / "rr.json"
    assert main(["train-reranker", "--index-dir", str(idx), "--dataset-dir", str(ds),
                 "--out", str(out)]) == 0
    assert json.loads(out.read_text())["status"] == "skipped-insufficient-data"
    with pytest.raises(RuntimeError, match="no trained reranker"):
        Searcher(idx).search("x", mode="rerank")


def test_bm25_only_index_and_empty_query(tiny, capsys):
    ds, idx = tiny
    assert main(["build", "--corpus", str(ds / "corpus.jsonl"), "--index-dir", str(idx),
                 "--encoder", "none"]) == 0
    s = Searcher(idx)
    assert s.search("", mode="bm25").hits == []
    with pytest.raises(RuntimeError, match="no dense index"):
        s.search("x", mode="dense")


def test_query_splits_are_disjoint_and_deterministic(tiny):
    ds, _ = tiny
    d = Dataset(ds)
    assert not set(d.train_qids) & set(d.val_qids)
    assert not (set(d.train_qids) | set(d.val_qids)) & set(d.test_qids)
    qids = [f"q{i}" for i in range(100)]
    assert split_train_val(qids) == split_train_val(list(reversed(qids)))
    assert len(split_train_val(qids)[1]) == 20
