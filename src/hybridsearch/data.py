"""BEIR SciFact download, loading, and query splits.

SciFact (Wadden et al., EMNLP 2020) as packaged by BEIR (Thakur et al.,
NeurIPS 2021 Datasets & Benchmarks). Each corpus record is one abstract with a
stable ``_id``; that record is the retrieval/evaluation unit here, exactly as
in BEIR's official qrels.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# MD5 published in the BEIR repository's dataset table.
SCIFACT_MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
SPLIT_SEED = 13


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ssl_context():
    """Verified TLS context. Prefers the OS trust store (``truststore``) because
    the BEIR host has been seen serving an incomplete chain that the OS can
    complete but Python's bundled CA file cannot. Verification is never
    disabled; the archive's MD5 is checked afterwards as well."""
    import ssl
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def download_scifact(data_dir: str | Path) -> Path:
    """Download + verify + extract into ``data_dir/scifact``. Idempotent."""
    data_dir = Path(data_dir)
    target = data_dir / "scifact"
    if (target / "corpus.jsonl").exists() and (target / "PROVENANCE.json").exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "scifact.zip"
    if not zip_path.exists():
        print(f"downloading {SCIFACT_URL}")
        tmp = zip_path.with_suffix(".part")
        with urllib.request.urlopen(SCIFACT_URL, timeout=120, context=_ssl_context()) as resp, \
                open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        tmp.replace(zip_path)
    md5 = _digest(zip_path, "md5")
    if md5 != SCIFACT_MD5:
        raise RuntimeError(f"scifact.zip md5 {md5} != expected {SCIFACT_MD5}; refusing to use it")
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            resolved = (data_dir / member).resolve()
            if not resolved.is_relative_to(data_dir.resolve()):
                raise RuntimeError(f"unsafe path in archive: {member}")
        zf.extractall(data_dir)
    provenance = {
        "dataset": "BEIR SciFact",
        "url": SCIFACT_URL,
        "md5": md5,
        "sha256": _digest(zip_path, "sha256"),
        "license": "CC BY-NC 2.0 (SciFact); see https://github.com/allenai/scifact",
        "citation": "Wadden et al., 'Fact or Fiction: Verifying Scientific Claims', EMNLP 2020; "
                    "Thakur et al., 'BEIR', NeurIPS 2021 Datasets and Benchmarks",
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return target


def load_queries(path: str | Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[str(rec["_id"])] = rec["text"]
    return out


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    """BEIR qrels TSV: header ``query-id corpus-id score``."""
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        if header[:2] != ["query-id", "corpus-id"]:
            raise ValueError(f"{path}: unexpected qrels header {header}")
        for row in reader:
            if row:
                qrels.setdefault(row[0], {})[row[1]] = int(row[2])
    return qrels


def split_train_val(qids: Iterable[str], val_fraction: float = 0.2,
                    seed: int = SPLIT_SEED) -> tuple[list[str], list[str]]:
    """Deterministic split by hashed ID (stable regardless of input order)."""
    ordered = sorted(qids, key=lambda q: hashlib.sha256(f"{seed}:{q}".encode()).hexdigest())
    n_val = round(len(ordered) * val_fraction)
    return sorted(ordered[n_val:]), sorted(ordered[:n_val])


class Dataset:
    """Queries + qrels + the three disjoint query sets used everywhere."""

    def __init__(self, root: str | Path) -> None:
        root = Path(root)
        self.root = root
        self.corpus_path = root / "corpus.jsonl"
        self.queries = load_queries(root / "queries.jsonl")
        self.train_qrels = load_qrels(root / "qrels" / "train.tsv")
        self.test_qrels = load_qrels(root / "qrels" / "test.tsv")
        overlap = set(self.train_qrels) & set(self.test_qrels)
        if overlap:
            raise ValueError(f"train/test query overlap: {sorted(overlap)[:5]}")
        self.train_qids, self.val_qids = split_train_val(self.train_qrels)
        self.test_qids = sorted(self.test_qrels)

    def split(self, name: str) -> tuple[list[str], dict[str, dict[str, int]]]:
        if name == "train":
            return self.train_qids, self.train_qrels
        if name == "val":
            return self.val_qids, self.train_qrels
        if name == "test":
            return self.test_qids, self.test_qrels
        raise ValueError(f"unknown split {name!r}")
