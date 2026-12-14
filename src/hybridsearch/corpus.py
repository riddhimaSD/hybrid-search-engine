"""Documents with stable IDs, loaded from BEIR-style JSONL."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        """Text that is indexed by both BM25 and the dense encoder."""
        return f"{self.title} {self.text}".strip()


def validate_doc_ids(doc_ids: Iterable[str]) -> list[str]:
    """IDs must be non-empty, unique strings without newlines."""
    seen: set[str] = set()
    out: list[str] = []
    for doc_id in doc_ids:
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"document ID must be a non-empty string, got {doc_id!r}")
        if "\n" in doc_id or "\r" in doc_id:
            raise ValueError(f"document ID may not contain newlines: {doc_id!r}")
        if doc_id in seen:
            raise ValueError(f"duplicate document ID: {doc_id!r}")
        seen.add(doc_id)
        out.append(doc_id)
    return out


def doc_ids_fingerprint(doc_ids: Iterable[str]) -> str:
    """SHA-256 over the ordered ID list; used to check index compatibility."""
    h = hashlib.sha256()
    for doc_id in doc_ids:
        h.update(doc_id.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def iter_jsonl_corpus(path: str | Path) -> Iterator[Document]:
    """Read BEIR corpus format: one JSON object per line with ``_id``,
    optional ``title`` and ``text``. Blank lines are skipped."""
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            doc_id = rec.get("_id", rec.get("id"))
            if doc_id is None:
                raise ValueError(f"{path}:{line_no}: record has no '_id'")
            yield Document(str(doc_id), rec.get("title") or "", rec.get("text") or "")


def load_corpus(path: str | Path) -> list[Document]:
    docs = list(iter_jsonl_corpus(path))
    validate_doc_ids(d.doc_id for d in docs)
    return docs
