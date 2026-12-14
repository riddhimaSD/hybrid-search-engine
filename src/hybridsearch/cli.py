"""Command-line interface: ``hybridsearch <command> ...`` (or ``python -m hybridsearch``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _print_result(res, searcher, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"query": res.query, "mode": res.mode, "backend": res.backend,
                          "timings_ms": res.timings_ms,
                          "hits": [{"rank": h.rank, "doc_id": h.doc_id, "score": h.score,
                                    "title": searcher.doc(h.doc_id)["title"], **h.details}
                                   for h in res.hits]}, indent=2))
        return
    label = res.mode + (f" ({res.backend})" if res.backend else "")
    print(f"query: {res.query!r}   mode: {label}   total: {res.timings_ms['total']:.1f} ms")
    if not res.hits:
        print("  (no results)")
    for h in res.hits:
        title = searcher.doc(h.doc_id)["title"]
        extra = []
        if "bm25_rank" in h.details and res.mode != "bm25":
            extra.append(f"bm25#{h.details['bm25_rank'] or '-'}")
        if "dense_rank" in h.details and res.mode != "dense":
            extra.append(f"dense#{h.details['dense_rank'] or '-'}")
        print(f"{h.rank:>3}. [{h.doc_id}] {h.score:8.4f}  {title[:80]}"
              + (f"  ({', '.join(extra)})" if extra else ""))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hybridsearch", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("download-scifact", help="download + verify BEIR SciFact")
    s.add_argument("--data-dir", default="data")

    s = sub.add_parser("build", help="build BM25 (+dense, +ScaNN) index from a JSONL corpus")
    s.add_argument("--corpus", required=True)
    s.add_argument("--index-dir", required=True)
    s.add_argument("--encoder", default="minilm", choices=["minilm", "hashing", "none"],
                   help="'hashing' is a test-only encoder; 'none' builds BM25 only")
    s.add_argument("--batch-size", type=int, default=64)
    s.add_argument("--threads", type=int, default=None, help="torch intra-op threads")
    s.add_argument("--scann", action="store_true", help="also build ScaNN (Linux only)")

    s = sub.add_parser("add-scann", help="build ScaNN from an existing dense index")
    s.add_argument("--index-dir", required=True)

    s = sub.add_parser("query", help="run one query")
    s.add_argument("query")
    s.add_argument("--index-dir", required=True)
    s.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid", "rerank"])
    s.add_argument("--backend", default="exact", choices=["exact", "scann"])
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--json", action="store_true")
    s.add_argument("--threads", type=int, default=None)

    s = sub.add_parser("tune", help="tune BM25 k1/b and RRF k/depth on train queries")
    s.add_argument("--index-dir", required=True)
    s.add_argument("--dataset-dir", required=True)
    s.add_argument("--backend", default="exact", choices=["exact", "scann"])
    s.add_argument("--out", required=True)

    s = sub.add_parser("train-reranker", help="train LambdaMART on train split, early-stop on val")
    s.add_argument("--index-dir", required=True)
    s.add_argument("--dataset-dir", required=True)
    s.add_argument("--backend", default="exact", choices=["exact", "scann"])
    s.add_argument("--out", required=True)

    s = sub.add_parser("evaluate", help="benchmark retrieval systems on a split")
    s.add_argument("--index-dir", required=True)
    s.add_argument("--dataset-dir", required=True)
    s.add_argument("--split", default="test", choices=["train", "val", "test"])
    s.add_argument("--systems", default="bm25,dense-exact,hybrid-exact,rerank-exact")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--warmup", type=int, default=20)
    s.add_argument("--threads", type=int, default=None)

    s = sub.add_parser("serve", help="run the local demo UI")
    s.add_argument("--index-dir", required=True)
    s.add_argument("--backend", default="exact", choices=["exact", "scann"])
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)

    a = p.parse_args(argv)

    if a.cmd == "download-scifact":
        from .data import download_scifact
        print(download_scifact(a.data_dir))
        return 0

    if a.cmd == "build":
        from .dense import get_encoder
        from .pipeline import build_index, load_docs
        docs = load_docs(a.corpus)
        enc = None if a.encoder == "none" else get_encoder(a.encoder, a.threads)
        report = build_index(docs, a.index_dir, enc, a.batch_size, a.scann,
                             show_progress=sys.stderr.isatty())
        print(json.dumps(report, indent=2))
        return 0

    if a.cmd == "add-scann":
        import json as _j

        from .pipeline import SearchConfig, Searcher, build_scann
        srch = Searcher(a.index_dir, load_reranker=False)
        info = build_scann(a.index_dir, srch.store, SearchConfig.load(a.index_dir))
        rp = Path(a.index_dir, "build_report.json")
        report = _j.loads(rp.read_text())
        report["components"]["scann"] = info
        rp.write_text(_j.dumps(report, indent=2))
        print(_j.dumps(info, indent=2))
        return 0

    from .data import Dataset
    from .dense import get_encoder
    from .pipeline import SearchConfig, Searcher

    def make_searcher(threads=None):
        cfg = SearchConfig.load(a.index_dir)
        enc = None
        if Path(a.index_dir, "dense").exists():
            enc = get_encoder(cfg.encoder, threads)
        return Searcher(a.index_dir, encoder=enc)

    if a.cmd == "query":
        srch = make_searcher(a.threads)
        _print_result(srch.search(a.query, a.mode, a.backend, a.k), srch, a.json)
        return 0

    if a.cmd in ("tune", "train-reranker"):
        from . import experiments
        srch = make_searcher()
        ds = Dataset(a.dataset_dir)
        fn = experiments.tune if a.cmd == "tune" else experiments.train_reranker
        report = fn(srch, ds, a.backend)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        brief = {k: v for k, v in report.items() if not k.endswith("_grid")}
        print(json.dumps(brief, indent=2)[:4000])
        return 0

    if a.cmd == "evaluate":
        from . import experiments
        srch = make_searcher(a.threads)
        ds = Dataset(a.dataset_dir)
        systems = [x.strip() for x in a.systems.split(",") if x.strip()]
        unknown = set(systems) - set(experiments.SYSTEMS)
        if unknown:
            p.error(f"unknown systems {sorted(unknown)}; choose from {list(experiments.SYSTEMS)}")
        summary = experiments.evaluate(srch, ds, systems, a.out_dir, a.split, warmup=a.warmup)
        print(experiments.markdown_table(summary))
        return 0

    if a.cmd == "serve":
        from .demo.server import serve
        serve(make_searcher(), a.backend, a.host, a.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
