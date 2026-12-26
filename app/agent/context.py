"""Context construction and management.

The agent never replays the raw message list.  Each step is built from:

* a static system prompt + skill catalog,
* the selected skill instructions, loaded at runtime,
* a rendered structured state,
* deduplicated and budgeted tool observations,
* one continuation instruction.

When observations do not fit, they are compressed into one-line summaries; when
enough are dropped, an optional LLM summarization pass folds them into the
state.  This is the Context Management (Feature B) implementation.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.agent.prompts import (
    CONTEXT_SUMMARIZER,
    CONTINUE_PROMPT,
    FULLNAME_RULE,
    SKILL_SELECT_NOTE,
    SYSTEM_PROMPT,
)
from app.agent.state import AgentState, domain_of


@dataclass
class Observation:
    step: int
    tool: str
    arguments: dict
    result: dict


def _skill_digest(bundle: str, chars: int = 500) -> str:
    """Structural skeleton of a skill bundle: headings, checklist and numbered
    step lines.  Keeps the clue-checklist usable while dropping prose."""
    keep: list[str] = []
    for line in (bundle or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if (
            stripped.startswith(("#", "- [ ]", "- [x]", "- ", "* "))
            or re.match(r"^\d+[.)]\s", stripped)
        ):
            keep.append(stripped)
    skeleton = "\n".join(keep)
    if len(skeleton) < chars // 2:
        # Too sparse to be a skeleton: fall back to the head of the bundle.
        skeleton = (bundle or "").strip()[:chars]
    return skeleton[:chars] + "\n[skill digest — full procedure shown in earlier steps]"


@dataclass
class ContextStats:
    total_chars: int
    approx_tokens: int
    observations_included: int
    observations_dropped: int
    skill_chars: int
    state_chars: int

    def to_dict(self) -> dict:
        return {
            "total_chars": self.total_chars,
            "approx_tokens": self.approx_tokens,
            "observations_included": self.observations_included,
            "observations_dropped": self.observations_dropped,
            "skill_chars": self.skill_chars,
            "state_chars": self.state_chars,
        }


class ContextManager:
    def __init__(
        self,
        max_chars: int = 26000,
        observation_limit: int = 2400,
        *,
        tight_observations: bool = False,
        search_result_limit: int = 8,
        search_snippet_chars: int = 360,
        staged_skills: bool = False,
        skill_digest_steps: int = 2,
        skill_digest_chars: int = 500,
        fullname_hint: bool = False,
    ):
        self.max_chars = max_chars
        self.observation_limit = observation_limit
        self.tight_observations = tight_observations
        self.search_result_limit = search_result_limit
        self.search_snippet_chars = search_snippet_chars
        self.staged_skills = staged_skills
        self.skill_digest_steps = skill_digest_steps
        self.skill_digest_chars = skill_digest_chars
        self.fullname_hint = fullname_hint

    # ------------------------------------------------------------------ build
    def build(
        self,
        state: AgentState,
        skill_bundles: list[tuple[str, str]],
        observations: list[Observation],
        catalog: list[dict],
        step: int,
        max_steps: int,
        last_thought: str = "",
    ) -> tuple[list[dict], ContextStats, list[Observation]]:
        catalog_text = "\n".join(
            f"- {item['name']}: {item['description']}" for item in catalog
        ) or "- (no skills installed)"
        system = SYSTEM_PROMPT.format(skill_catalog=catalog_text)
        if self.fullname_hint:
            system += FULLNAME_RULE

        continue_text = CONTINUE_PROMPT.format(
            step=step + 1,
            max_steps=max_steps,
            tool_calls=state.tool_calls,
            remaining=max(0, max_steps - step - 1),
            last_thought=(last_thought or "(none yet)")[:1200],
            default_method=state.default_method,
        )

        # Reserve room for the fixed parts and the observations.
        base_len = len(system) + len(continue_text)
        state_budget = min(6500, max(2200, int((self.max_chars - base_len) * 0.45)))
        state_text = state.summary(max_chars=state_budget)
        skill_budget = min(
            self.max_chars - base_len - len(state_text) - 2400,
            sum(len(text) for _, text in skill_bundles) or 0,
            max(2400, self.max_chars // 3),
        )
        skill_messages: list[dict] = []
        used_skill = 0
        for name, bundle in skill_bundles:
            if skill_budget <= 200:
                break
            chunk_budget = max(600, skill_budget // max(1, len(skill_bundles)))
            if self.staged_skills and step >= self.skill_digest_steps:
                # Stage 3: after the opening steps the full procedure is
                # already in earlier context; ship only its skeleton.
                text = _skill_digest(bundle, self.skill_digest_chars)
            else:
                text = bundle[:chunk_budget]
                if len(bundle) > chunk_budget:
                    text += "\n...[skill truncated to fit context budget]"
            header = SKILL_SELECT_NOTE.format(names=name, reason=state.skill_reasons.get(name, ""))
            content = f"LOADED SKILL (runtime)\n{header}\n\n{text}"
            skill_messages.append({"role": "system", "content": content})
            used_skill += len(content)
            skill_budget -= len(content)

        messages: list[dict] = [{"role": "system", "content": system}, *skill_messages]
        messages.append(
            {
                "role": "user",
                "content": "CURRENT STRUCTURED STATE (authoritative; built from tool results, not raw chat)\n"
                + state_text,
            }
        )

        # Deduplicate observations, newest wins for identical targets.
        deduped, dropped = self._dedupe(observations)
        included: list[Observation] = []
        obs_parts: list[str] = []
        remaining = self.max_chars - sum(len(m["content"]) for m in messages) - len(continue_text)
        for obs in reversed(deduped):  # newest first
            text = self._format_observation(obs, self.observation_limit)
            if len(text) <= remaining:
                included.append(obs)
                obs_parts.append(text)
                remaining -= len(text)
            else:
                compact = self._compact_observation(obs)
                if len(compact) + 1 <= remaining:
                    obs_parts.append(compact)
                    remaining -= len(compact) + 1
                    dropped.append(obs)
                else:
                    dropped.append(obs)
        obs_parts.reverse()
        included.reverse()

        if obs_parts:
            messages.append(
                {
                    "role": "user",
                    "content": "RECENT TOOL OBSERVATIONS (deduplicated, newest last)\n"
                    + "\n\n".join(obs_parts),
                }
            )
        messages.append({"role": "user", "content": continue_text})

        total_chars = sum(len(m["content"]) for m in messages)
        stats = ContextStats(
            total_chars=total_chars,
            approx_tokens=int(total_chars / 4),
            observations_included=len(included),
            observations_dropped=max(0, len(dropped)),
            skill_chars=used_skill,
            state_chars=len(state_text),
        )
        return messages, stats, dropped

    # -------------------------------------------------------------- summarize
    def summarize_dropped(self, state: AgentState, dropped: list[Observation], llm) -> int:
        if getattr(llm, "is_mock", False) or not dropped:
            return 0
        if state.context_summary:
            return 0
        material = "\n".join(self._compact_observation(obs) for obs in dropped[-24:])
        if len(material) < 200:
            return 0
        try:
            response = llm.chat(
                [
                    {"role": "system", "content": CONTEXT_SUMMARIZER},
                    {"role": "user", "content": material[:6000]},
                ],
                tools=None,
                temperature=0.0,
                max_tokens=280,
            )
        except Exception:
            return 0
        text = (response.content or "").strip()
        if text:
            state.context_summary = text[:1200]
            state.add_log("Compressed older observations into a state summary.")
        return response.total_tokens

    # ------------------------------------------------------------------ utils
    def _dedupe(self, observations: list[Observation]) -> tuple[list[Observation], list[Observation]]:
        seen: set[str] = set()
        kept_reversed: list[Observation] = []
        dropped: list[Observation] = []
        for obs in reversed(observations):
            key = self._key(obs)
            if key in seen:
                dropped.append(obs)
                continue
            seen.add(key)
            kept_reversed.append(obs)
        kept = list(reversed(kept_reversed))
        return kept, dropped

    @staticmethod
    def _key(obs: Observation) -> str:
        args = obs.arguments or {}
        if obs.tool == "search":
            return f"search:{args.get('query', '')}:{args.get('method', 'hybrid')}"
        if obs.tool == "open_document":
            return f"open:{args.get('doc_id', '')}"
        if obs.tool == "find_in_document":
            return f"find:{args.get('doc_id', '')}:{args.get('query', '')}"
        if obs.tool == "get_document_metadata":
            return f"meta:{args.get('doc_id', '')}"
        return f"{obs.tool}:{json.dumps(args, sort_keys=True)[:120]}"

    def _format_observation(self, obs: Observation, limit: int) -> str:
        result = obs.result or {}
        head = f"[step {obs.step}] {obs.tool}"
        if obs.tool == "search":
            results = result.get("results", [])
            result_n = self.search_result_limit if self.tight_observations else 8
            snippet_n = self.search_snippet_chars if self.tight_observations else 360
            lines = [
                f"{head} query={result.get('query', '')!r} method={result.get('method', '')} "
                f"({len(results)} results)"
            ]
            if result.get("note"):
                lines.append(f"  note: {result['note']}")
            for index, item in enumerate(results[:result_n], start=1):
                url = item.get("url", "")
                if self.tight_observations:
                    url = domain_of(url)  # the path never influenced a click
                lines.append(
                    f"  [{index}] doc_id={item.get('doc_id')} score={item.get('score')} "
                    f"sources={','.join(item.get('matched_by', []))} url={url[:90]}"
                )
                lines.append(f"      {item.get('snippet', '')[:snippet_n]}")
            text = "\n".join(lines)
        elif obs.tool == "open_document":
            if "error" in result:
                return f"{head} error: {result['error']}"
            text = (
                f"{head} doc_id={result.get('doc_id')} chars {result.get('start')}-{result.get('end')} "
                f"of {result.get('total_chars')} url={result.get('url', '')}\n"
                f"  {result.get('text', '')}"
            )
        elif obs.tool == "find_in_document":
            if "error" in result:
                return f"{head} error: {result['error']}"
            lines = [
                f"{head} doc_id={result.get('doc_id')} terms={result.get('terms')} "
                f"counts={result.get('term_counts')}"
            ]
            for hit in result.get("hits", [])[:5]:
                lines.append(f"  @{hit.get('offset')} [{hit.get('term')}] {hit.get('snippet', '')[:320]}")
            text = "\n".join(lines)
        else:
            text = f"{head} {json.dumps(result, ensure_ascii=False)[:900]}"
        if len(text) > limit:
            text = text[: limit - 30].rstrip() + "\n  ...[observation truncated]"
        return text

    @staticmethod
    def _compact_observation(obs: Observation) -> str:
        result = obs.result or {}
        args = obs.arguments or {}
        if obs.tool == "search":
            ids = [str(item.get("doc_id")) for item in result.get("results", [])[:5]]
            return f"[step {obs.step}] search {args.get('query', '')!r} -> {', '.join(ids) or 'no results'}"
        if obs.tool == "open_document":
            return (
                f"[step {obs.step}] open {args.get('doc_id')} chars "
                f"{result.get('start')}-{result.get('end')}"
            )
        if obs.tool == "find_in_document":
            return f"[step {obs.step}] find {args.get('query')!r} in {args.get('doc_id')} -> {len(result.get('hits', []))} hits"
        return f"[step {obs.step}] {obs.tool} {json.dumps(args, ensure_ascii=False)[:90]}"
