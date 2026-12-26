"""Disk-backed document collection and sparse BM25 retrieval.

The corpus is stored in a single SQLite database:

* ``docs``      -- one row per document (docid, text, url)
* ``docs_fts``  -- an FTS5 external-content index using the Porter stemmer

FTS5 ships with CPython and implements Okapi BM25 (``bm25()``), so the sparse
retriever needs no extra service and no multi-gigabyte in-memory index.  The
external-content layout avoids storing the document text twice.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-_]*")
_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is",
    "are", "was", "were", "be", "been", "being", "that", "this", "these",
    "those", "it", "its", "as", "by", "with", "from", "who", "whom", "whose",
    "which", "what", "when", "where", "why", "how", "did", "does", "do",
    "had", "has", "have", "their", "they", "them", "he", "she", "his", "her",
    "our", "your", "my", "me", "him", "us", "under", "over", "after",
    "before", "during", "than", "then", "there", "here", "also", "such",
    "into", "about", "more", "most", "other", "some", "any", "all", "not",
    "but", "if", "we", "you",
}


class IndexNotReady(RuntimeError):
    """Raised when the sparse index has not been built yet."""


def query_terms(query: str, max_terms: int = 16) -> list[str]:
    terms = [t.lower() for t in _TOKEN_RE.findall(query or "")]
    # Keep short but meaningful tokens (years, initials are often 2 chars).
    terms = [t for t in terms if len(t) > 1 and t not in _STOPWORDS]
    seen: set[str] = set()
    out: list[str] = []
    for term in terms:
        if term not in seen:
            seen.add(term)
            out.append(term)
        if len(out) >= max_terms:
            break
    return out


def fts_match_query(query: str, require_all: bool = False) -> str | None:
    terms = query_terms(query)
    if not terms:
        return None
    joiner = " AND " if require_all else " OR "
    return joiner.join(f'"{t}"' for t in terms)


def make_snippet(text: str, query: str, width: int = 460, center: int | None = None) -> str:
    """Return a query-centred snippet with ``<<...>>`` highlights.

    ``center`` anchors the window on the passage the reranker scored best
    (an offset into ``text``); without it the first query-term hit is used,
    exactly as before.
    """
    if not text:
        return ""
    terms = query_terms(query)
    lower = text.lower()
    pos = -1
    if center is not None:
        pos = max(0, min(int(center), max(0, len(text) - 1)))
    else:
        for term in terms:
            pos = lower.find(term)
            if pos >= 0:
                break
    if pos < 0:
        snippet = text[:width]
    else:
        start = max(0, pos - width // 3)
        end = min(len(text), start + width)
        start = max(0, end - width)
        snippet = text[start:end]
    snippet = re.sub(r"\s+", " ", snippet).strip()
    # Highlight term occurrences without breaking the LLM's ability to read it.
    if terms:
        pattern = re.compile(r"(" + "|".join(re.escape(t) for t in terms) + r")", re.IGNORECASE)
        snippet = pattern.sub(r"<<\1>>", snippet)
    return snippet


@dataclass
class SparseHit:
    doc_id: str
    score: float
    snippet: str
    url: str = ""


class CorpusStore:
    """Read-only access to the corpus with one connection per thread."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self._local = threading.local()

    # ------------------------------------------------------------------ basics
    @property
    def exists(self) -> bool:
        return self.db_path.exists() and self.db_path.stat().st_size > 0

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if not self.exists:
                raise IndexNotReady(
                    f"Corpus index not found at {self.db_path}. "
                    "Run: python scripts/build_indexes.py --sparse"
                )
            conn = sqlite3.connect(
                f"file:{self.db_path.as_posix()}?mode=ro",
                uri=True,
                check_same_thread=False,
                timeout=30,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA cache_size = -160000")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ------------------------------------------------------------------- reads
    def stats(self) -> dict:
        if not self.exists:
            return {"ready": False, "documents": 0, "size_bytes": 0}
        conn = self._conn()
        try:
            row = conn.execute("SELECT COUNT(*) AS n FROM docs").fetchone()
            return {
                "ready": True,
                "documents": int(row["n"]) if row else 0,
                "size_bytes": self.db_path.stat().st_size,
            }
        except sqlite3.Error:
            return {"ready": False, "documents": 0, "size_bytes": self.db_path.stat().st_size}

    def get(self, doc_id: str) -> dict | None:
        row = self._conn().execute(
            "SELECT docid, text, url FROM docs WHERE docid = ?", (str(doc_id),)
        ).fetchone()
        return dict(row) if row else None

    def get_many(self, doc_ids: Iterable[str]) -> dict[str, dict]:
        ids = [str(d) for d in doc_ids]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn().execute(
            f"SELECT docid, text, url FROM docs WHERE docid IN ({placeholders})", ids
        ).fetchall()
        return {row["docid"]: dict(row) for row in rows}

    def metadata(self, doc_id: str) -> dict | None:
        row = self._conn().execute(
            "SELECT docid, url, length(text) AS chars FROM docs WHERE docid = ?",
            (str(doc_id),),
        ).fetchone()
        if not row:
            return None
        url = row["url"] or ""
        return {
            "doc_id": row["docid"],
            "url": url,
            "chars": int(row["chars"]),
            "words": int(row["chars"] / 6) if row["chars"] else 0,
            "source": _domain(url),
        }

    # --------------------------------------------------------------- retrieval
    def search_sparse(
        self,
        query: str,
        top_k: int = 8,
        min_results: int | None = None,
        and_first: bool = True,
    ) -> list[SparseHit]:
        """BM25 retrieval, preferring an AND query over the default OR.

        ``min_results`` is the caller-facing ``top_k`` (not the internal
        candidate pool size): the AND result set is used only when it is at
        least that large, otherwise the broader OR query runs instead.  With
        ``and_first=False`` the behaviour is the previous OR-only search.
        """
        and_match = fts_match_query(query, require_all=True) if and_first else None
        if and_match:
            rows = self._run_fts(and_match, top_k)
            needed = int(min_results if min_results is not None else top_k)
            if len(rows) >= needed:
                return rows
        match = fts_match_query(query)
        if not match:
            return []
        return self._run_fts(match, top_k)

    def _run_fts(self, match: str, top_k: int) -> list[SparseHit]:
        sql = (
            "SELECT d.docid AS docid, d.url AS url, bm25(docs_fts) AS rank, "
            "snippet(docs_fts, 0, '<<', '>>', ' … ', 30) AS snip "
            "FROM docs_fts JOIN docs d ON d.rowid = docs_fts.rowid "
            "WHERE docs_fts MATCH ? ORDER BY rank LIMIT ?"
        )
        try:
            rows = self._conn().execute(sql, (match, int(top_k))).fetchall()
        except sqlite3.OperationalError:
            # A malformed FTS expression should never take the agent down.
            return []
        return [
            SparseHit(
                doc_id=row["docid"],
                score=float(-row["rank"]),
                snippet=_clean_snippet(row["snip"]),
                url=row["url"] or "",
            )
            for row in rows
        ]

    def search_like(self, query: str, top_k: int = 8) -> list[SparseHit]:
        """Very small fallback used only for smoke tests."""
        terms = query_terms(query, max_terms=5)
        if not terms:
            return []
        clauses = " AND ".join("lower(text) LIKE ?" for _ in terms)
        params = [f"%{t}%" for t in terms] + [int(top_k)]
        rows = self._conn().execute(
            f"SELECT docid, text, url FROM docs WHERE {clauses} LIMIT ?", params
        ).fetchall()
        return [
            SparseHit(
                doc_id=row["docid"],
                score=1.0,
                snippet=make_snippet(row["text"], query),
                url=row["url"] or "",
            )
            for row in rows
        ]


def _clean_snippet(snippet: str) -> str:
    return re.sub(r"\s+", " ", snippet or "").strip()


def _domain(url: str) -> str:
    match = re.match(r"https?://([^/]+)", url or "")
    return match.group(1).replace("www.", "") if match else ""
