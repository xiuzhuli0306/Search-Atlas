"""Cross-encoder reranker for the fused candidate pool.

The reranker is a local BGE-reranker-v2-m3 loaded lazily on first use (the
same double-lock pattern as ``dense.py``).  It is a tool-internal operation:
0 API calls, 0 tokens, only ~2-5s of extra latency per search on CPU.  When
the model is missing or fails to load, the manager silently falls back to the
plain RRF order — reranking must never break retrieval.
"""
from __future__ import annotations

import threading
from pathlib import Path

from .corpus import query_terms


def build_passage(
    text: str,
    query: str,
    hit_window: int = 600,
    head: int = 300,
    max_chars: int = 1600,
) -> tuple[str, int | None]:
    """Build the passage a document is reranked on.

    Returns ``(passage, center)`` where the passage is the document head plus
    a window around the first query-term hit (±600 chars), and ``center`` is
    the hit offset — the manager uses it to centre the snippet on the same
    passage the reranker scored best.  ``center`` is None when no term hits,
    in which case only the head is used and the snippet keeps default
    behaviour.
    """
    text = text or ""
    if not text:
        return "", None
    terms = query_terms(query)
    lower = text.lower()
    pos = -1
    for term in terms:
        pos = lower.find(term)
        if pos >= 0:
            break
    if pos < 0:
        return text[:head], None
    start = max(0, pos - hit_window)
    end = min(len(text), pos + hit_window)
    window = text[start:end]
    if start > head:
        passage = text[:head] + "\n...[doc]...\n" + window
    else:
        # The hit is already inside the head region; one window is enough.
        passage = text[: max(end, head)]
    return passage[:max_chars], pos


class Reranker:
    """Lazy, thread-safe CrossEncoder wrapper with a failure breaker."""

    name = "rerank"
    label = "Reranker (BGE-reranker-v2-m3)"

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_length: int = 512,
        batch_size: int = 16,
    ):
        self.model_path = str(model_path)
        self.device_pref = device
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._model = None
        self._failed = False
        self._error = ""

    # ------------------------------------------------------------------ state
    @property
    def available(self) -> bool:
        if self._failed:
            return False
        local = Path(self.model_path)
        if local.exists():
            return (local / "config.json").exists() or local.is_file()
        # A HuggingFace hub id ("BAAI/bge-reranker-v2-m3") resolves at load
        # time; treat it as available and let the breaker handle offline.
        return "/" in self.model_path and not self.model_path.startswith(("\\", "."))

    def _load(self):
        if self._model is not None or self._failed:
            return self._model
        with self._init_lock:
            if self._model is not None or self._failed:
                return self._model
            try:
                from sentence_transformers import CrossEncoder

                device = self._device()
                self._model = CrossEncoder(
                    self.model_path,
                    device=device,
                    max_length=self.max_length,
                )
            except Exception as exc:
                # Never retry on every search: one failure latches the
                # reranker off for the process lifetime.
                self._failed = True
                self._error = f"{type(exc).__name__}: {exc}"
                return None
        return self._model

    def _device(self) -> str:
        pref = self.device_pref
        if pref and pref != "auto":
            return pref
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    # ------------------------------------------------------------------ rank
    def rank(self, query: str, passages: list[str]) -> list[float] | None:
        """Score (query, passage) pairs; None means unavailable/failed."""
        model = self._load()
        if model is None or not passages:
            return None
        pairs = [(query, passage if passage else " ") for passage in passages]
        with self._lock:
            try:
                scores = model.predict(pairs, batch_size=self.batch_size)
            except Exception as exc:
                self._failed = True
                self._error = f"{type(exc).__name__}: {exc}"
                return None
        return [float(score) for score in scores]

    def info(self) -> dict:
        return {
            "name": self.name,
            "label": self.label,
            "available": self.available,
            "enabled": not self._failed,
            "model": Path(self.model_path).name or self.model_path,
            "device": self.device_pref,
            "error": self._error or None,
        }
