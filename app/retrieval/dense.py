"""Dense retrievers.

Two categories are implemented on top of the same FAISS inner-product index:

* ``BGEDenseRetriever``     -- encoder-based dense retrieval (BGE-base-en-v1.5)
* ``QwenDenseRetriever``    -- instruction-aware retrieval (Qwen3-Embedding-0.6B)

Document embeddings are built once by ``scripts/build_indexes.py``.  Models are
loaded lazily only when the corresponding method is actually used.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .corpus import IndexNotReady

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QWEN_QUERY_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query: "
)


@dataclass
class DenseHit:
    doc_id: str
    score: float


def _resolve_device(preference: str = "auto") -> str:
    if preference and preference != "auto":
        return preference
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class _FaissRetriever:
    name = "dense"
    label = "Dense"

    def __init__(self, index_dir: Path, model_path: str, device: str = "auto"):
        self.index_dir = Path(index_dir)
        self.index_path = self.index_dir / "index.faiss"
        self.docids_path = self.index_dir / "docids.json"
        self.meta_path = self.index_dir / "meta.json"
        self.model_path = model_path
        self.device_pref = device
        self._lock = threading.Lock()
        # Guards lazy initialisation: the startup warmup thread and a real
        # request can otherwise load the model twice (or read the index while
        # it is being deserialised).
        self._init_lock = threading.Lock()
        self._index = None
        self._docids: list[str] | None = None
        self._model = None
        self._device = None

    @property
    def available(self) -> bool:
        return self.index_path.exists() and self.docids_path.exists()

    def _load_artifacts(self) -> None:
        if self._index is not None:
            return
        with self._init_lock:
            if self._index is not None:
                return
            if not self.available:
                raise IndexNotReady(
                    f"{self.label} index not found at {self.index_path}. "
                    "Run: python scripts/build_indexes.py"
                )
            import faiss

            # faiss' file IO uses narrow paths and fails on non-ASCII project
            # directories (common on Windows).  Serialise through memory instead.
            payload = np.frombuffer(self.index_path.read_bytes(), dtype=np.uint8)
            self._index = faiss.deserialize_index(payload)
            with open(self.docids_path, "r", encoding="utf-8") as fh:
                self._docids = [str(x) for x in json.load(fh)]

    def _load_model(self):
        if self._model is not None:
            return self._model
        with self._init_lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    "sentence-transformers is required for dense retrieval. "
                    "Install requirements.txt first."
                ) from exc
            self._device = _resolve_device(self.device_pref)
            self._model = SentenceTransformer(self.model_path, device=self._device)
            return self._model

    def encode_query(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, top_k: int = 30) -> list[DenseHit]:
        self._load_artifacts()
        assert self._index is not None and self._docids is not None
        qvec = self.encode_query(query)
        with self._lock:
            scores, indices = self._index.search(qvec, min(top_k, self._index.ntotal))
        hits: list[DenseHit] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0 or idx >= len(self._docids):
                continue
            hits.append(DenseHit(doc_id=self._docids[idx], score=float(score)))
        return hits

    def info(self) -> dict:
        meta = {}
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        return {
            "name": self.name,
            "label": self.label,
            "available": self.available,
            "model": meta.get("model", Path(self.model_path).name),
            "dim": meta.get("dim"),
            "documents": meta.get("documents"),
            "index_dir": str(self.index_dir),
        }


class BGEDenseRetriever(_FaissRetriever):
    name = "dense"
    label = "Dense (BGE)"

    def encode_query(self, query: str) -> np.ndarray:
        model = self._load_model()
        text = BGE_QUERY_INSTRUCTION + query
        with self._lock:
            vec = model.encode(
                [text],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return np.asarray(vec, dtype=np.float32)


class QwenDenseRetriever(_FaissRetriever):
    name = "instruction"
    label = "Instruction-aware (Qwen3)"

    def encode_query(self, query: str) -> np.ndarray:
        model = self._load_model()
        try:
            with self._lock:
                vec = model.encode(
                    [query],
                    prompt_name="query",
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
        except Exception:
            # Some sentence-transformers versions do not expose named prompts.
            with self._lock:
                vec = model.encode(
                    [QWEN_QUERY_INSTRUCTION + query],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
        return np.asarray(vec, dtype=np.float32)


def require_files(*paths: Path) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise IndexNotReady("Missing index files: " + ", ".join(str(p) for p in missing))
