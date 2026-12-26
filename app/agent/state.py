"""Structured agent state.

The LLM never receives the raw conversation history.  It receives a rendered
view of this object: selected evidence, visited documents, search progress and
a compressed step log.  This is the substrate for the context-management
feature.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# Advisory mirror of the tool-layer search pause (SEARCH_PAUSE_MIN_SEARCHES
# in config.py), read from the environment so the rendered state never
# contradicts the actual pause threshold.
_PAUSE_MIN_SEARCHES = _env_int("SEARCH_PAUSE_MIN_SEARCHES", 6)


def domain_of(url: str) -> str:
    try:
        host = urlparse(url).netloc
        return host.replace("www.", "")
    except Exception:
        return ""


@dataclass
class VisitedDoc:
    doc_id: str
    url: str = ""
    snippet: str = ""
    first_seen_step: int = 0
    opened: bool = False
    open_count: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def domain(self) -> str:
        return domain_of(self.url)


@dataclass
class Evidence:
    doc_id: str
    quote: str
    note: str = ""
    step: int = 0
    origin: str = "opened"  # opened | find | submit
    verified: bool = False


@dataclass
class SearchRecord:
    query: str
    method: str
    result_ids: list[str]
    step: int
    elapsed_ms: float = 0.0


@dataclass
class AgentState:
    question: str
    qid: str = ""
    sub_queries: list[str] = field(default_factory=list)
    visited: dict[str, VisitedDoc] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    search_history: list[SearchRecord] = field(default_factory=list)
    step_log: list[str] = field(default_factory=list)
    context_summary: str = ""
    candidate_answer: str | None = None
    final_answer: str | None = None
    confidence: float | None = None
    loaded_skills: list[str] = field(default_factory=list)
    skill_reasons: dict[str, str] = field(default_factory=dict)
    default_method: str = "hybrid"
    unverified_submits: int = 0
    paused_searches: int = 0
    step: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    # ---------------------------------------------------------------- updates
    def add_sub_queries(self, queries: list[str]) -> None:
        for query in queries:
            query = re.sub(r"\s+", " ", (query or "")).strip()[:300]
            if query and query.lower() not in {q.lower() for q in self.sub_queries}:
                self.sub_queries.append(query)
        self.sub_queries = self.sub_queries[:10]

    def record_search(self, query: str, method: str, result: dict) -> None:
        results = result.get("results", []) if isinstance(result, dict) else []
        ids: list[str] = []
        for item in results:
            doc_id = str(item.get("doc_id", ""))
            if not doc_id:
                continue
            ids.append(doc_id)
            doc = self.visited.get(doc_id)
            if doc is None:
                self.visited[doc_id] = VisitedDoc(
                    doc_id=doc_id,
                    url=item.get("url", ""),
                    snippet=item.get("snippet", ""),
                    first_seen_step=self.step,
                )
            else:
                if item.get("url") and not doc.url:
                    doc.url = item["url"]
                if item.get("snippet") and not doc.snippet:
                    doc.snippet = item["snippet"]
        self.search_history.append(
            SearchRecord(
                query=query,
                method=result.get("method", method) if isinstance(result, dict) else method,
                result_ids=ids,
                step=self.step,
                elapsed_ms=float(result.get("elapsed_ms", 0) or 0) if isinstance(result, dict) else 0.0,
            )
        )
        self.search_history = self.search_history[-30:]
        self.add_log(f"Searched `{query[:80]}` -> {len(ids)} docs")

    def record_open(self, doc_id: str, chunk: dict) -> None:
        doc = self.visited.get(doc_id)
        if doc is None:
            doc = VisitedDoc(doc_id=doc_id, url=chunk.get("url", ""), first_seen_step=self.step)
            self.visited[doc_id] = doc
        doc.opened = True
        doc.open_count += 1
        if chunk.get("url"):
            doc.url = chunk["url"]
        text = (chunk.get("text") or "").strip()
        if text:
            excerpt = re.sub(r"\s+", " ", text)[:280]
            doc.notes.append(f"chars {chunk.get('start', 0)}-{chunk.get('end', 0)}: {excerpt}")
            doc.notes = doc.notes[-3:]
            self.add_evidence(doc_id, excerpt, note=f"opened chars {chunk.get('start', 0)}-{chunk.get('end', 0)}", origin="opened")
        self.add_log(f"Opened doc {doc_id} ({chunk.get('start', 0)}-{chunk.get('end', 0)})")

    def record_find(self, doc_id: str, result: dict) -> None:
        hits = result.get("hits", []) if isinstance(result, dict) else []
        for hit in hits[:2]:
            snippet = (hit.get("snippet") or "").strip()
            if snippet:
                self.add_evidence(doc_id, snippet[:320], note="find_in_document hit", origin="find")
        if hits:
            self.add_log(f"Found {len(hits)} hit(s) in doc {doc_id}")

    def add_evidence(self, doc_id: str, quote: str, note: str = "", origin: str = "opened") -> None:
        quote = re.sub(r"\s+", " ", (quote or "")).strip()
        if not quote:
            return
        key = (doc_id, quote[:120].lower())
        for item in self.evidence:
            if (item.doc_id, item.quote[:120].lower()) == key:
                return
        self.evidence.append(
            Evidence(doc_id=doc_id, quote=quote[:600], note=note, step=self.step, origin=origin)
        )
        # Prefer submitted/verified evidence, then opened quotes; keep a bounded list.
        if len(self.evidence) > 14:
            self.evidence.sort(key=lambda e: (e.origin == "submit", e.origin == "opened", e.step))
            self.evidence = self.evidence[-14:]

    def add_submitted_evidence(self, items: list) -> None:
        for item in items or []:
            if isinstance(item, dict):
                doc_id = str(item.get("doc_id") or item.get("docid") or "")
                quote = str(item.get("quote") or item.get("evidence") or "")
                if doc_id:
                    self.add_evidence(doc_id, quote or "(submitted evidence)", note="agent submitted", origin="submit")

    def set_candidate(self, answer: str, confidence: float | None = None) -> None:
        answer = (answer or "").strip()
        if answer:
            self.candidate_answer = answer
            if confidence is not None:
                self.confidence = confidence
            self.add_log(f"Candidate answer: {answer[:100]}")

    def add_log(self, line: str) -> None:
        line = re.sub(r"\s+", " ", (line or "")).strip()
        if line:
            self.step_log.append(f"[{self.step}] {line}")
            self.step_log = self.step_log[-24:]

    def finish(self, answer: str, confidence: float | None = None) -> None:
        self.final_answer = (answer or "").strip()
        if confidence is not None:
            self.confidence = confidence
        self.finished_at = time.time()

    # --------------------------------------------------------------- rendering
    def summary(self, max_chars: int = 6500) -> str:
        lines: list[str] = [
            f"QUESTION: {self.question}",
            f"STEP: {self.step}",
            f"DEFAULT RETRIEVAL METHOD: {self.default_method}",
        ]
        opened_count = sum(1 for doc in self.visited.values() if doc.opened)
        if len(self.search_history) >= 3 and opened_count == 0:
            lines.append(
                "IMPORTANT: No document has been opened yet. Pick the most promising "
                "doc_id from the results and call open_document before searching again "
                "or submitting an answer."
            )
        elif len(self.search_history) >= _PAUSE_MIN_SEARCHES and opened_count <= 1:
            lines.append(
                f"IMPORTANT: {len(self.search_history)} searches have produced only "
                f"{opened_count} opened document(s). Searching again is unlikely to help. "
                "Open the most promising doc_id listed under VISITED DOCUMENTS, read it, "
                "and use find_in_document to check the decisive clue."
            )
        if self.sub_queries:
            lines.append("ACTIVE SUB-QUERIES:")
            lines.extend(f"  - {q}" for q in self.sub_queries[-8:])
        if self.evidence:
            lines.append("SELECTED EVIDENCE:")
            for index, item in enumerate(self.evidence[-10:], start=1):
                note = f" ({item.note})" if item.note else ""
                lines.append(f'  E{index} [{item.doc_id}]{note}: "{item.quote[:360]}"')
        if self.visited:
            lines.append("VISITED DOCUMENTS:")
            ordered = sorted(
                self.visited.values(),
                key=lambda d: (not d.opened, d.first_seen_step),
            )[:18]
            for doc in ordered:
                state = "opened" if doc.opened else "seen"
                lines.append(f"  {doc.doc_id} [{state}] {doc.domain} {doc.url[:100]}")
        if self.search_history:
            lines.append("SEARCH PROGRESS:")
            for record in self.search_history[-8:]:
                lines.append(
                    f"  {record.method}: `{record.query[:90]}` -> {len(record.result_ids)} results"
                )
        if self.context_summary:
            lines.append("EARLIER-CONTEXT SUMMARY:")
            lines.append(f"  {self.context_summary[:900]}")
        if self.candidate_answer:
            lines.append(f"CANDIDATE ANSWER: {self.candidate_answer[:500]}")
        if self.step_log:
            lines.append("RECENT ACTIONS:")
            lines.extend(f"  {line}" for line in self.step_log[-14:])
        text = "\n".join(lines)
        if len(text) > max_chars:
            # Keep the head (question + evidence) and the tail (progress).
            head = text[: int(max_chars * 0.7)]
            tail = text[-int(max_chars * 0.25) :]
            text = head + "\n...[state trimmed]...\n" + tail
        return text

    def router_summary(self) -> str:
        visited = len(self.visited)
        opened = sum(1 for doc in self.visited.values() if doc.opened)
        return (
            f"step={self.step}; searches={len(self.search_history)}; "
            f"visited={visited}; opened={opened}; evidence={len(self.evidence)}; "
            f"candidate={self.candidate_answer or 'none'}"
        )

    def to_ui(self) -> dict:
        return {
            "question": self.question,
            "step": self.step,
            "sub_queries": self.sub_queries,
            "loaded_skills": self.loaded_skills,
            "candidate_answer": self.candidate_answer,
            "tool_calls": self.tool_calls,
            "total_tokens": self.total_tokens,
            "visited": [
                {
                    "doc_id": doc.doc_id,
                    "url": doc.url,
                    "domain": doc.domain,
                    "opened": doc.opened,
                    "snippet": doc.snippet[:260],
                }
                for doc in sorted(self.visited.values(), key=lambda d: (not d.opened, d.first_seen_step))[:24]
            ],
            "evidence": [
                {
                    "doc_id": item.doc_id,
                    "quote": item.quote[:400],
                    "note": item.note,
                    "origin": item.origin,
                }
                for item in self.evidence
            ],
            "searches": [
                {
                    "query": record.query,
                    "method": record.method,
                    "results": len(record.result_ids),
                }
                for record in self.search_history[-10:]
            ],
        }

    def elapsed_s(self) -> float:
        end = self.finished_at or time.time()
        return round(end - self.started_at, 2)
