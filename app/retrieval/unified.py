"""The single retrieval tool exposed to the agent.

All three retrieval categories live behind :meth:`RetrieverManager.search`.
The agent sees one tool with an optional ``method`` parameter and cannot call
individual retrievers directly.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from config import Settings

from .corpus import CorpusStore, IndexNotReady, make_snippet
from .dense import BGEDenseRetriever, DenseHit, QwenDenseRetriever
from .rerank import Reranker, build_passage

METHOD_ALIASES = {
    "hybrid": "hybrid",
    "auto": "hybrid",
    "sparse": "sparse",
    "bm25": "sparse",
    "lexical": "sparse",
    "dense": "dense",
    "bge": "dense",
    "instruction": "instruction",
    "instruction-aware": "instruction",
    "qwen": "instruction",
    "qwen3": "instruction",
}

METHOD_LABELS = {
    "sparse": "Sparse BM25",
    "dense": "Dense BGE",
    "instruction": "Instruction-aware Qwen3",
}


class RetrieverManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.corpus = CorpusStore(settings.sparse_db)
        self.bge = BGEDenseRetriever(
            settings.bge_dir, settings.bge_model, settings.retriever_device
        )
        self.qwen = QwenDenseRetriever(
            settings.qwen_dir, settings.qwen_model, settings.retriever_device
        )
        self._retrievers = {
            "sparse": self.corpus,
            "dense": self.bge,
            "instruction": self.qwen,
        }
        self.reranker = Reranker(
            settings.rerank_model,
            device=settings.rerank_device,
            max_length=settings.rerank_max_length,
            batch_size=settings.rerank_batch_size,
        )
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="retriever")

    # ------------------------------------------------------------------ status
    def available_methods(self) -> list[str]:
        methods = []
        if self.corpus.exists:
            methods.append("sparse")
        if self.bge.available:
            methods.append("dense")
        if self.qwen.available:
            methods.append("instruction")
        return methods

    def status(self) -> dict:
        corpus_stats = self.corpus.stats()
        return {
            "corpus": corpus_stats,
            "methods": [
                {
                    "name": "sparse",
                    "label": METHOD_LABELS["sparse"],
                    "available": self.corpus.exists,
                    "backend": "SQLite FTS5 / Okapi BM25",
                },
                {**self.bge.info(), "label": METHOD_LABELS["dense"]},
                {**self.qwen.info(), "label": METHOD_LABELS["instruction"]},
                self.reranker.info(),
            ],
            "available": self.available_methods(),
        }

    # --------------------------------------------------------------- searching
    def search(self, query: str, method: str = "hybrid", top_k: int = 8) -> dict[str, Any]:
        query = (query or "").strip()
        if not query:
            return {"query": query, "method": method, "results": [], "note": "Empty query."}

        method = METHOD_ALIASES.get((method or "hybrid").lower(), "hybrid")
        top_k = max(1, min(int(top_k or 8), 20))
        available = self.available_methods()
        if not available:
            raise IndexNotReady(
                "No retrieval index is available. Run: python scripts/build_indexes.py"
            )

        note = ""
        if method == "hybrid":
            methods = available
        elif method in available:
            methods = [method]
        else:
            methods = available
            note = f"Requested method '{method}' is unavailable; used {', '.join(available)} instead."

        started = time.perf_counter()
        candidate_k = max(40, top_k * 5)
        note_parts: list[str] = [note] if note else []
        per_method: dict[str, list[DenseHit]] = {}
        if len(methods) == 1:
            try:
                per_method[methods[0]] = self._run_method(methods[0], query, candidate_k, top_k)
            except Exception as exc:
                per_method[methods[0]] = []
                note_parts.append(f"{methods[0]} retriever failed: {type(exc).__name__}")
        else:
            futures = {
                m: self._pool.submit(self._run_method, m, query, candidate_k, top_k)
                for m in methods
            }
            for name, future in futures.items():
                try:
                    per_method[name] = future.result()
                except Exception as exc:
                    per_method[name] = []
                    # A retriever dying must degrade, not raise: keep the
                    # remaining methods and say why in the note.
                    note_parts.append(f"{name} retriever failed: {type(exc).__name__}")

        successful = {name: hits for name, hits in per_method.items() if hits}
        if not successful:
            return {
                "query": query,
                "method": "hybrid" if len(methods) > 1 else methods[0],
                "results": [],
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
                "note": " | ".join(note_parts) or "No matching documents.",
                "methods_used": methods,
            }

        fused: dict[str, dict[str, Any]] = {}
        k = 60.0
        weights = getattr(self.settings, "rrf_weights", {}) or {}
        top1_bonus = float(getattr(self.settings, "rrf_top1_bonus", 0.0) or 0.0)
        for name, hits in successful.items():
            weight = float(weights.get(name, 1.0))
            for rank, hit in enumerate(hits):
                entry = fused.setdefault(
                    hit.doc_id, {"doc_id": hit.doc_id, "rrf": 0.0, "sources": {}}
                )
                entry["rrf"] += weight / (k + rank + 1)
                if rank == 0 and top1_bonus:
                    # A retriever's own first choice should not be averaged
                    # away by the other two (report Table 4, query 1026).
                    entry["rrf"] += top1_bonus
                entry["sources"][name] = {"rank": rank + 1, "score": round(hit.score, 4)}

        pool_size = max(top_k, int(getattr(self.settings, "rerank_pool", 40)))
        ranked = sorted(fused.values(), key=lambda item: item["rrf"], reverse=True)[:pool_size]
        docs = self.corpus.get_many([item["doc_id"] for item in ranked]) if self.corpus.exists else {}

        # ---------------------------------------------------------- rerank
        best_doc: str | None = None
        best_center: int | None = None
        if self._should_rerank(successful, len(ranked)):
            candidate_n = min(int(getattr(self.settings, "rerank_candidates", 20)), len(ranked))
            candidates = ranked[:candidate_n]
            passages: list[str] = []
            centers: list[int | None] = []
            for item in candidates:
                passage, center = build_passage(
                    docs.get(item["doc_id"], {}).get("text", ""), query
                )
                passages.append(passage)
                centers.append(center)
            scores = self.reranker.rank(query, passages)
            if scores is not None:
                order = sorted(range(candidate_n), key=lambda i: scores[i], reverse=True)
                ranked = (
                    [{**candidates[i], "rerank_score": round(scores[i], 4)} for i in order]
                    + ranked[candidate_n:]
                )
                best_doc = ranked[0]["doc_id"]
                best_center = centers[order[0]]
                note_parts.append(f"reranked top-{candidate_n} of {len(successful)}-way fusion")

        ranked = ranked[:top_k]
        results = []
        for item in ranked:
            doc = docs.get(item["doc_id"], {})
            # Centre the snippet on the passage the reranker liked best.
            center = best_center if item["doc_id"] == best_doc else None
            snippet = make_snippet(doc.get("text", ""), query, center=center) if doc else ""
            entry = {
                "doc_id": item["doc_id"],
                "score": round(item["rrf"], 5),
                "url": doc.get("url", ""),
                "snippet": snippet,
                "matched_by": sorted(item["sources"].keys()),
                "source_ranks": item["sources"],
            }
            if "rerank_score" in item:
                entry["rerank_score"] = item["rerank_score"]
            results.append(entry)

        return {
            "query": query,
            "method": "hybrid" if len(methods) > 1 else methods[0],
            "methods_used": methods,
            "results": results,
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
            "note": " | ".join(note_parts),
        }

    def _should_rerank(self, successful: dict[str, list[DenseHit]], pool_size: int) -> bool:
        """Rerank only when enabled, possible, and (optionally) the
        retrievers disagree about rank 1 — the speed guard for CPU runs."""
        if not getattr(self.settings, "rerank_enable", False) or pool_size < 2:
            return False
        if not self.reranker.available:
            return False
        if getattr(self.settings, "rerank_disagree_only", False):
            tops = {hits[0].doc_id for hits in successful.values() if hits}
            if len(tops) <= 1:
                return False
        return True

    def warmup(self) -> dict[str, str]:
        """Load every available retriever's artifacts and run one tiny query.

        The first dense request otherwise pays model-loading and CUDA
        initialisation costs (tens of seconds).  The web app calls this in a
        background thread so the first real question is responsive.
        """
        report: dict[str, str] = {}
        for name in self.available_methods():
            started = time.perf_counter()
            try:
                self._run_method(name, "warmup query", 1)
                report[name] = f"ok in {time.perf_counter() - started:.1f}s"
            except Exception as exc:  # a broken retriever must not crash startup
                report[name] = f"failed: {exc}"
        return report

    def _run_method(
        self, name: str, query: str, top_k: int, min_results: int | None = None
    ) -> list[DenseHit]:
        if name == "sparse":
            if not self.corpus.exists:
                return []
            return [
                DenseHit(doc_id=hit.doc_id, score=hit.score)
                for hit in self.corpus.search_sparse(
                    query,
                    top_k,
                    min_results=min_results,
                    and_first=self.settings.bm25_and_first,
                )
            ]
        if name == "dense":
            return self.bge.search(query, top_k)
        if name == "instruction":
            return self.qwen.search(query, top_k)
        return []

    # ------------------------------------------------------------------- misc
    def document_chunk(self, doc_id: str, start: int = 0, max_chars: int = 4000) -> dict:
        doc = self.corpus.get(doc_id)
        if not doc:
            return {"error": f"Document {doc_id} was not found."}
        text = doc["text"] or ""
        total = len(text)
        start = max(0, min(int(start or 0), max(0, total - 1)))
        max_chars = max(200, min(int(max_chars or 4000), 8000))
        end = min(total, start + max_chars)
        return {
            "doc_id": str(doc_id),
            "url": doc.get("url", ""),
            "start": start,
            "end": end,
            "total_chars": total,
            "text": text[start:end],
            "has_more": end < total,
            "next_start": end if end < total else None,
        }
