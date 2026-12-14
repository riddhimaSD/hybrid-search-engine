"""Dense retrieval: pinned sentence encoder, exact search and ScaNN.

* ``MiniLMEncoder`` -- sentence-transformers/all-MiniLM-L6-v2 at a pinned
  Hugging Face revision, CPU only, batch encoding, L2-normalised output so
  dot product == cosine similarity.
* ``HashingEncoder`` -- deterministic bag-of-words hashing. **Test-only**: it
  has no semantic knowledge; it exists so unit tests and CI smoke tests never
  download a model.
* ``ExactDenseSearcher`` -- brute-force dot product over all embeddings. The
  correctness baseline for ANN recall.
* ``ScannSearcher`` -- Google ScaNN (tree partitioning + anisotropic
  quantisation + exact re-ordering). Linux-only wheels. If ScaNN is not
  importable a ``ScannUnavailableError`` is raised; there is deliberately no
  silent fallback to exact search.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .analysis import tokenize
from .corpus import doc_ids_fingerprint
from .ranking import tie_rank_for, top_k

FORMAT_VERSION = 1
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class Encoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray: ...


class MiniLMEncoder:
    name = f"{MODEL_NAME}@{MODEL_REVISION}"
    dim = 384

    def __init__(self, num_threads: int | None = None) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        if num_threads:
            torch.set_num_threads(num_threads)
        self.num_threads = torch.get_num_threads()
        self.model = SentenceTransformer(
            MODEL_NAME, revision=MODEL_REVISION, device="cpu", trust_remote_code=False
        )
        self.max_seq_length = int(self.model.max_seq_length)

    def encode(self, texts: Sequence[str], batch_size: int = 64,
               show_progress: bool = False) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = self.model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.ascontiguousarray(emb, dtype=np.float32)


class HashingEncoder:
    """TEST-ONLY encoder: signed feature hashing of analysed tokens."""

    name = "hashing-test-encoder-v1"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str], batch_size: int = 64,
               show_progress: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize(text):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
                out[row, h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out


def get_encoder(name: str, num_threads: int | None = None) -> Encoder:
    if name in ("minilm", MiniLMEncoder.name):
        return MiniLMEncoder(num_threads=num_threads)
    if name in ("hashing", HashingEncoder.name):
        return HashingEncoder()
    raise ValueError(f"unknown encoder {name!r} (expected 'minilm' or 'hashing')")


# ---------------------------------------------------------------- storage
@dataclass
class DenseStore:
    """Document embeddings + metadata, persisted as embeddings.npy + manifest."""

    doc_ids: list[str]
    embeddings: np.ndarray  # float32[N, dim], L2-normalised
    encoder_name: str

    def save(self, directory: str | Path, extra: dict | None = None) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "embeddings.npy", self.embeddings)
        manifest = {
            "kind": "dense",
            "format_version": FORMAT_VERSION,
            "encoder": self.encoder_name,
            "dim": int(self.embeddings.shape[1]),
            "num_docs": len(self.doc_ids),
            "dtype": "float32",
            "normalized": True,
            "doc_ids_sha256": doc_ids_fingerprint(self.doc_ids),
            **(extra or {}),
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, doc_ids: list[str],
             expected_encoder: str | None = None) -> DenseStore:
        """Load and validate against the BM25 index's doc ID list."""
        d = Path(directory)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("kind") != "dense" or manifest.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"{d}: not a dense index of format {FORMAT_VERSION}")
        if manifest["doc_ids_sha256"] != doc_ids_fingerprint(doc_ids):
            raise ValueError(f"{d}: dense index was built for a different corpus/ID order")
        if expected_encoder and manifest["encoder"] != expected_encoder:
            raise ValueError(
                f"{d}: built with encoder {manifest['encoder']!r} but queries would use "
                f"{expected_encoder!r}; rebuild or pick the matching encoder"
            )
        emb = np.load(d / "embeddings.npy")
        if emb.shape != (len(doc_ids), manifest["dim"]) or emb.dtype != np.float32:
            raise ValueError(f"{d}: embeddings shape/dtype {emb.shape}/{emb.dtype} mismatch")
        return cls(doc_ids, emb, manifest["encoder"])


# --------------------------------------------------------------- searchers
class ExactDenseSearcher:
    backend = "exact"

    def __init__(self, store: DenseStore) -> None:
        self.store = store
        self.tie_rank = tie_rank_for(store.doc_ids)
        self._all = np.arange(len(store.doc_ids), dtype=np.int64)

    def search(self, qvec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (internal_ids, scores) ordered by (-score, doc_id)."""
        if k <= 0 or self._all.size == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        scores = self.store.embeddings @ qvec.astype(np.float32, copy=False)
        ids = top_k(scores, self._all, k, self.tie_rank)
        return ids, scores[ids]


class ScannUnavailableError(RuntimeError):
    pass


def scann_available() -> bool:
    try:
        import scann  # noqa: F401
    except Exception:
        return False
    return True


def _import_scann():
    try:
        import scann
    except Exception as exc:  # ImportError, or OSError from a broken native lib
        raise ScannUnavailableError(
            "ScaNN is not importable in this environment "
            f"({type(exc).__name__}: {exc}). ScaNN ships Linux x86_64/aarch64 wheels only; "
            "use Linux, WSL2 or the provided GitHub Actions workflow. "
            "Use --backend exact for exact dense search instead."
        ) from exc
    return scann


@dataclass(frozen=True)
class ScannConfig:
    num_leaves: int = 64
    num_leaves_to_search: int = 16
    training_sample_size: int = 100_000
    dims_per_block: int = 2
    anisotropic_quantization_threshold: float = 0.2
    reorder: int = 200
    # Asymmetric hashing trains 16 centroids per block and partitioning needs
    # several points per leaf; below this size ScaNN is run with its
    # brute-force scorer instead. ``mode`` records which one was used.
    min_docs_for_tree_ah: int = 1000
    mode: str = "tree_ah"

    def resolved(self, n: int) -> ScannConfig:
        """Clamp to corpus size so tiny corpora still build."""
        leaves = max(1, min(self.num_leaves, n))
        return ScannConfig(
            mode="tree_ah" if n >= self.min_docs_for_tree_ah else "brute_force",
            min_docs_for_tree_ah=self.min_docs_for_tree_ah,
            num_leaves=leaves,
            num_leaves_to_search=max(1, min(self.num_leaves_to_search, leaves)),
            training_sample_size=min(self.training_sample_size, n),
            dims_per_block=self.dims_per_block,
            anisotropic_quantization_threshold=self.anisotropic_quantization_threshold,
            reorder=self.reorder,
        )


class ScannSearcher:
    backend = "scann"

    def __init__(self, store: DenseStore, searcher, config: ScannConfig) -> None:
        self.store = store
        self.searcher = searcher
        self.config = config
        self.tie_rank = tie_rank_for(store.doc_ids)

    @classmethod
    def build(cls, store: DenseStore, config: ScannConfig = ScannConfig()) -> ScannSearcher:
        scann = _import_scann()
        n = len(store.doc_ids)
        if n == 0:
            raise ValueError("cannot build a ScaNN index over an empty corpus")
        cfg = config.resolved(n)
        base = scann.scann_ops_pybind.builder(store.embeddings, 10, "dot_product")
        if cfg.mode == "brute_force":
            return cls(store, base.score_brute_force().build(), cfg)
        builder = (
            base
            .tree(
                num_leaves=cfg.num_leaves,
                num_leaves_to_search=cfg.num_leaves_to_search,
                training_sample_size=cfg.training_sample_size,
            )
            .score_ah(
                cfg.dims_per_block,
                anisotropic_quantization_threshold=cfg.anisotropic_quantization_threshold,
            )
            .reorder(cfg.reorder)
        )
        return cls(store, builder.build(), cfg)

    def search(self, qvec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        k_eff = min(k, len(self.store.doc_ids))
        ids, scores = self.searcher.search(
            qvec.astype(np.float32, copy=False),
            final_num_neighbors=k_eff,
            pre_reorder_num_neighbors=max(self.config.reorder, k_eff),
        )
        ids = np.asarray(ids, dtype=np.int64)
        # Re-reordered candidates carry exact dot products; apply the project's
        # tie-break contract so equal scores order by external doc ID.
        exact = self.store.embeddings[ids] @ qvec.astype(np.float32, copy=False)
        order = np.lexsort((self.tie_rank[ids], -exact))
        return ids[order], exact[order]

    def save(self, directory: str | Path) -> None:
        d = Path(directory).resolve()
        d.mkdir(parents=True, exist_ok=True)
        self.searcher.serialize(str(d))
        _make_assets_relocatable(d)
        meta = {
            "kind": "scann",
            "format_version": FORMAT_VERSION,
            "config": asdict(self.config),
            "doc_ids_sha256": doc_ids_fingerprint(self.store.doc_ids),
            "encoder": self.store.encoder_name,
        }
        (d / "hybridsearch_scann.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path, store: DenseStore) -> ScannSearcher:
        d = Path(directory)
        meta = json.loads((d / "hybridsearch_scann.json").read_text(encoding="utf-8"))
        if meta["doc_ids_sha256"] != doc_ids_fingerprint(store.doc_ids):
            raise ValueError(f"{d}: ScaNN index was built for a different corpus")
        if meta["encoder"] != store.encoder_name:
            raise ValueError(f"{d}: ScaNN index encoder {meta['encoder']!r} != dense store")
        scann = _import_scann()
        searcher = scann.scann_ops_pybind.load_searcher(str(d.resolve()))
        return cls(store, searcher, ScannConfig(**meta["config"]))


def _make_assets_relocatable(d: Path) -> None:
    """ScaNN records each asset's path as given to ``serialize`` and prefixes the
    artifacts directory again in ``load_searcher``, so a relative index dir
    fails to reload ("indexes/x/scann/indexes/x/scann/..."). Store bare file
    names instead: loading then resolves them inside whatever directory the
    index lives in, which also makes the index safe to move."""
    assets = d / "scann_assets.pbtxt"
    if not assets.exists():
        return
    text = assets.read_text(encoding="utf-8")
    for prefix in {str(d) + "/", str(d) + "\\", d.as_posix() + "/"}:
        text = text.replace(prefix, "")
    assets.write_text(text, encoding="utf-8")


def build_dense_store(
    doc_ids: list[str], texts: Sequence[str], encoder: Encoder,
    batch_size: int = 64, show_progress: bool = False,
) -> tuple[DenseStore, float]:
    t0 = time.perf_counter()
    emb = encoder.encode(texts, batch_size=batch_size, show_progress=show_progress)
    return DenseStore(doc_ids, emb, encoder.name), time.perf_counter() - t0


def ann_recall(approx_ids: Sequence[int], exact_ids: Sequence[int]) -> float:
    """|approx ∩ exact| / |exact| for one query (neighbour recall, not relevance)."""
    if len(exact_ids) == 0:
        return 1.0
    return len(set(approx_ids) & set(exact_ids)) / len(exact_ids)
