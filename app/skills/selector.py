"""Automatic skill selection.

The router sees only the skill catalog (names + descriptions).  It returns zero,
one or two skill names with a short reason.  A deterministic heuristic is used
as a fallback and in mock mode, so the system still demonstrates automatic
selection without an API key.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .loader import SkillLoader


@dataclass
class SkillSelection:
    names: list[str] = field(default_factory=list)
    reason: str = ""
    source: str = "heuristic"
    tokens: int = 0


class SkillSelector:
    def __init__(self, loader: SkillLoader, llm=None, max_skills: int = 1):
        self.loader = loader
        self.llm = llm
        # Initial routing is single-select: loading two skills up front raised
        # tokens by ~23% and cost one EM on the validation set.  State-triggered
        # skills during the loop are not capped by this.
        self.max_skills = max(1, int(max_skills))

    # ------------------------------------------------------------------ public
    def select_initial(self, question: str, state=None) -> SkillSelection:
        if self.llm is not None and not getattr(self.llm, "is_mock", False):
            routed = self._llm_route(question, state)
            if routed is not None:
                return routed
        names = self._heuristic(question, state, include_recovery=False)
        reason = self._explain(names)
        return SkillSelection(names=names, reason=reason, source="heuristic")

    def select_for_state(self, state) -> SkillSelection:
        """Rules that fire *during* the loop based on search progress."""
        loaded = set(getattr(state, "loaded_skills", []))
        names: list[str] = []
        reason = ""

        recent = getattr(state, "search_history", [])[-2:]
        if len(recent) >= 2 and "search-recovery" not in loaded:
            no_new = all(len(record.result_ids) == 0 for record in recent)
            same_docs = (
                len(recent) == 2
                and recent[0].result_ids
                and recent[0].result_ids == recent[1].result_ids
            )
            if no_new or same_docs:
                names.append("search-recovery")
                reason = "Two consecutive searches returned no new documents."

        if getattr(state, "candidate_answer", None) and "answer-verification" not in loaded:
            if "answer-verification" not in names:
                names.append("answer-verification")
                reason = reason or "A candidate answer exists and should be verified before submission."

        return SkillSelection(names=names, reason=reason, source="state")

    # ------------------------------------------------------------------- llm
    def _llm_route(self, question: str, state=None) -> SkillSelection | None:
        catalog = self.loader.catalog()
        catalog_text = "\n".join(f"- {item['name']}: {item['description']}" for item in catalog)
        system = (
            "You are the skill router of a search agent. Choose at most one skill whose "
            "procedure would help with the current question. If the question has only one "
            "or two clues, a plain search is enough: choose none. Never invent names. "
            "Return strict JSON only, with this shape: "
            '{"skills": ["skill-name"], "reason": "one short sentence"}.\n\n'
            f"Available skills:\n{catalog_text}"
        )
        user = f"Question:\n{question}"
        if state is not None:
            summary = getattr(state, "router_summary", lambda: "")()
            if summary:
                user += f"\n\nCurrent search state:\n{summary}"
        try:
            response = self.llm.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                tools=None,
                temperature=0.0,
                max_tokens=220,
            )
        except Exception:
            return None
        payload = _extract_json(response.content)
        if not isinstance(payload, dict):
            return None
        raw_names = payload.get("skills", [])
        if isinstance(raw_names, str):
            raw_names = [raw_names]
        valid = [name for name in raw_names if isinstance(name, str) and name in self.loader.names]
        # Deduplicate and cap at the configured initial-routing limit.
        seen = []
        for name in valid:
            if name not in seen:
                seen.append(name)
        seen = seen[: self.max_skills]
        reason = str(payload.get("reason", "")).strip()[:400]
        return SkillSelection(
            names=seen,
            reason=reason or "Selected by the LLM skill router.",
            source="llm",
            tokens=response.total_tokens,
        )

    # ------------------------------------------------------------- heuristic
    def _heuristic(self, question: str, state=None, include_recovery: bool = True) -> list[str]:
        q = (question or "").lower()
        names: list[str] = []

        clue_words = [
            "born", "birth", "award", "discovered", "founded", "company", "degree",
            "phd", "married", "served", "won", "published", "invented", "released",
            "located", "died", "age", "year", "decade", "century", "member",
        ]
        clue_hits = sum(1 for word in clue_words if word in q)
        if len(q) > 220 or q.count(",") >= 4 or clue_hits >= 3:
            names.append("multi-clue-decomposition")

        entity_phrases = [
            "shares the name", "same name", "namesake", "first and last name",
            "full name", "famous actor", "identify the", "which person",
        ]
        if any(phrase in q for phrase in entity_phrases):
            names.append("entity-disambiguation")

        if include_recovery and state is not None:
            recent = getattr(state, "search_history", [])[-2:]
            if len(recent) >= 2 and all(not r.result_ids for r in recent):
                names.append("search-recovery")

        if state is not None and getattr(state, "candidate_answer", None):
            names.append("answer-verification")

        if not names and len(q) > 120:
            names.append("multi-clue-decomposition")
        return names[: self.max_skills]

    @staticmethod
    def _explain(names: list[str]) -> str:
        reasons = {
            "multi-clue-decomposition": "The question contains several independent constraints.",
            "entity-disambiguation": "The target may be confused with a namesake.",
            "search-recovery": "Recent searches were unproductive.",
            "answer-verification": "A candidate answer should be checked before submission.",
        }
        if not names:
            return "No skill is needed for this straightforward lookup."
        return " ".join(reasons.get(name, name) for name in names)


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else None
    except Exception:
        return None
