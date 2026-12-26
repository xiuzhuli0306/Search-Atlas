"""The iterative tool-using search agent."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from app.agent.context import ContextManager, Observation
from app.agent.prompts import FINALIZE_PROMPT, FORCE_ANSWER_PROMPT, FULLNAME_RULE, SYSTEM_PROMPT
from app.agent.state import AgentState
from app.answer import clean_answer, surface_polish
from app.llm import LLMError
from app.retrieval.unified import RetrieverManager
from app.skills.loader import SkillLoader
from app.skills.selector import SkillSelection, SkillSelector
from app.tools.registry import (
    answer_is_supported,
    build_registry,
    snap_answer_final,
    verified_texts,
)
from config import Settings

EventCallback = Callable[[dict], None]

# Content words of an answer that ONLY reappear in the question are an echo,
# not a prediction (round-4 echo filter).  Mirrors _first_query's stop set.
_ECHO_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "who", "what", "was",
    "were", "is", "are", "for", "to", "by", "with", "that", "this", "their",
    "they", "it", "its", "as", "at", "from", "which", "when", "where", "how",
    "did", "does", "do", "had", "has", "have", "not", "but", "also",
}

_REFUSAL_PATTERN = re.compile(
    r"\b(?:i (?:cannot|can't|can not|am unable|was unable)|unable to (?:determine|find|identify|answer)"
    r"|cannot (?:determine|find|identify|answer)|insufficient evidence"
    r"|no (?:document|evidence|information) (?:was|is|has)|not enough (?:information|evidence))\b",
    re.IGNORECASE,
)


def _looks_like_refusal(text: str) -> bool:
    """True for prose that declines to answer (never a valid prediction)."""
    return bool(text and _REFUSAL_PATTERN.search(text))


_REFUSAL_LEAK_RE = re.compile(
    r"\b(?:don'?t have enough|do not have enough"
    r"|not able to (?:determine|find|identify|answer)"
    r"|no (?:reliable|verified) (?:answer|evidence))\b",
    re.IGNORECASE,
)


def _finalize_answer_invalid(
    text: str, strict: bool, question: str = "", echo_filter: bool = False
) -> bool:
    """Finalize-output filter.  Strict mode (round 2, FINALIZE_STRICT_FILTER)
    additionally blanks refusal leaks the base pattern missed ("I don't have
    enough verified evidence", qid 882); they fall through to the FORCE retry
    and the candidate fallback chain.  The echo filter (round 4,
    FINALIZE_ECHO_FILTER) blanks answers whose content words all occur in the
    question itself (qid 120 answered with the question's own opening) — a
    long all-question-token answer is never a real prediction."""
    if _looks_like_refusal(text):
        return True
    answer = (text or "").strip()
    if strict and (answer.endswith("?") or _REFUSAL_LEAK_RE.search(answer)):
        return True
    if echo_filter and question:
        tokens = [
            t.lower()
            for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", answer)
            if t.lower() not in _ECHO_STOPWORDS
        ]
        # >=3 content words: short legit answers ("Yes") must never be blanked.
        if len(tokens) >= 3:
            question_tokens = {
                t.lower() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", question)
            }
            if all(t in question_tokens for t in tokens):
                return True
    return False


@dataclass
class AgentResult:
    record: dict
    state: AgentState
    trajectory: list[dict] = field(default_factory=list)
    error: str | None = None
    skills: list[str] = field(default_factory=list)
    duration_s: float = 0.0


class SearchAgent:
    def __init__(
        self,
        settings: Settings,
        manager: RetrieverManager,
        skill_loader: SkillLoader,
        llm,
    ):
        self.settings = settings
        self.manager = manager
        self.skill_loader = skill_loader
        self.llm = llm
        self.selector = SkillSelector(
            skill_loader, llm, max_skills=settings.router_max_skills
        )
        self.context = ContextManager(
            max_chars=settings.max_context_chars,
            observation_limit=settings.observation_char_limit,
            tight_observations=settings.observation_tight,
            search_result_limit=settings.search_observation_results,
            search_snippet_chars=settings.search_snippet_chars,
            staged_skills=settings.staged_skills,
            skill_digest_steps=settings.skill_digest_steps,
            skill_digest_chars=settings.skill_digest_chars,
            fullname_hint=settings.prompt_fullname_hint,
        )

    # ------------------------------------------------------------------- run
    def run(
        self,
        question: str,
        qid: str = "",
        method: str = "hybrid",
        max_steps: int | None = None,
        use_skills: bool = True,
        on_event: EventCallback | None = None,
    ) -> AgentResult:
        started = time.time()
        state = AgentState(question=question.strip(), qid=str(qid or ""))
        state.default_method = (method or "hybrid").strip().lower() or "hybrid"
        state.step = 1
        trajectory: list[dict] = []
        observations: list[Observation] = []
        skill_bundles: list[tuple[str, str]] = []
        last_thought = ""
        error: str | None = None
        max_steps = int(max_steps or self.settings.max_steps)
        effective_max = max_steps
        # "auto" thinking starts disabled and upgrades once the run looks hard.
        thinking_auto = self.settings.llm_thinking == "auto"
        thinking_mode: str | None = "disabled" if thinking_auto else None
        candidate_first_step: int | None = None
        auto_submit_done = False
        conversion_probe_done = False
        result: AgentResult | None = None

        def emit(kind: str, **payload) -> dict:
            event = {
                "type": kind,
                "step": state.step,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **payload,
            }
            # State/context snapshots are UI-only; keep the submitted
            # trajectory focused on the actual agent process.
            if kind not in {"state", "context", "done"}:
                trajectory.append(
                    {
                        "step": state.step,
                        "kind": kind,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        **payload,
                    }
                )
            if on_event:
                try:
                    on_event(event)
                except Exception:
                    pass
            return event

        try:
            emit("start", question=state.question, qid=state.qid, max_steps=max_steps)

            # ------------------------------------------------------ skill routing
            if use_skills:
                selection = self.selector.select_initial(state.question, state)
                state.total_tokens += selection.tokens
            else:
                selection = SkillSelection(reason="Skills disabled for this run.", source="disabled")
            if use_skills and selection.names:
                self._activate(
                    state, selection.names, selection.reason, selection.source,
                    skill_bundles, emit,
                )
            emit(
                "skill",
                skills=state.loaded_skills,
                selected=selection.names if use_skills else [],
                reason=selection.reason,
                source=selection.source,
                disabled=not use_skills,
                tokens=selection.tokens,
            )
            if selection.tokens:
                emit("context", note="skill router", tokens=selection.tokens)
            emit("state", state=state.to_ui())

            registry = build_registry(self.manager, state)

            # ------------------------------------------------------- agent loop
            step_index = 0
            while step_index < effective_max:
                state.step = step_index + 1
                step_index += 1  # advanced here so `continue` stays safe
                messages, stats, dropped = self.context.build(
                    state=state,
                    skill_bundles=skill_bundles,
                    observations=observations,
                    catalog=self.skill_loader.catalog(),
                    step=state.step - 1,
                    max_steps=effective_max,
                    last_thought=last_thought,
                )
                if (
                    self.settings.summarize_context
                    and len(dropped) >= 4
                    and not state.context_summary
                ):
                    used = self.context.summarize_dropped(state, dropped, self.llm)
                    if used:
                        state.total_tokens += used
                        state.add_log("Summarised older observations (context compression).")
                emit("context", context=stats.to_dict(), dropped=stats.observations_dropped)

                response = self.llm.chat(
                    messages,
                    tools=registry.schemas(),
                    tool_choice="auto",
                    mock_state=state,
                    thinking=thinking_mode,
                )
                self._add_usage(state, response)
                emit(
                    "assistant",
                    content=response.content,
                    tool_calls=[
                        {"id": call.id, "name": call.name, "arguments": call.arguments}
                        for call in response.tool_calls
                    ],
                    tokens={
                        "prompt": response.prompt_tokens,
                        "completion": response.completion_tokens,
                        "total": response.total_tokens,
                    },
                    finish_reason=response.finish_reason,
                )
                if response.content:
                    last_thought = response.content
                    self._maybe_extract_candidate(state, response.content, self.settings)
                if state.candidate_answer and candidate_first_step is None:
                    candidate_first_step = state.step

                if not response.tool_calls:
                    # A first response with no search is ungrounded. Force one
                    # retrieval call, then let the model continue.
                    if not state.search_history:
                        self._forced_search(state, registry, observations, emit)
                        emit("state", state=state.to_ui())
                        continue
                    if _looks_like_refusal(response.content):
                        if state.step >= effective_max:
                            break  # finalisation will force a best-effort answer
                        # A refusal is never a valid prediction.  Push the agent
                        # back to work while budget remains.
                        observations.append(
                            Observation(
                                step=state.step,
                                tool="instruction",
                                arguments={},
                                result={
                                    "error": (
                                        "Refusing is not allowed. Do not say the evidence is "
                                        "insufficient. Open a retrieved document and keep "
                                        "investigating, or submit your best-supported candidate "
                                        "with submit_answer."
                                    )
                                },
                            )
                        )
                        state.add_log("Rejected a refusal; continuing the investigation.")
                        emit("state", state=state.to_ui())
                        continue
                    answer = clean_answer(response.content) or state.candidate_answer
                    if not answer:
                        break
                    answer = self._finalize_surface(state, answer)
                    state.set_candidate(answer)
                    state.finish(answer)
                    emit("final", answer=answer, confidence=state.confidence, reason="model_final_text")
                    break

                submitted = False
                for call in response.tool_calls[: self.settings.max_tool_calls_per_step]:
                    state.tool_calls += 1
                    emit(
                        "tool_call",
                        call_id=call.id,
                        tool=call.name,
                        arguments=call.arguments,
                    )
                    result = registry.execute(call.name, call.arguments)
                    emit("tool_result", call_id=call.id, tool=call.name, result=result)
                    observations.append(
                        Observation(
                            step=state.step,
                            tool=call.name,
                            arguments=call.arguments,
                            result=result,
                        )
                    )
                    if call.name == "submit_answer" and result.get("accepted"):
                        submitted = True
                        emit("final", answer=result.get("answer"), confidence=result.get("confidence"))
                        break
                    emit("state", state=state.to_ui())

                if submitted:
                    break

                # --------------------------------------------- adaptive control
                if (
                    self.settings.adaptive_steps
                    and effective_max < self.settings.extended_steps
                    and state.step == self.settings.adaptive_check_step
                    and not state.candidate_answer
                ):
                    # Hard questions die at the ceiling without a candidate
                    # (report §4.5(3)); extra tokens land only on them.
                    effective_max = self.settings.extended_steps
                    state.add_log(
                        f"Step budget extended to {effective_max}: no candidate by step {state.step}."
                    )
                    emit("context", note=f"step budget extended to {effective_max}")

                # ------------------------------------------ conversion probe (B3)
                if (
                    self.settings.conversion_probe
                    and not conversion_probe_done
                    and not state.candidate_answer
                    and state.step >= max(2, effective_max // 2)
                    and state.search_history
                ):
                    conversion_probe_done = self._conversion_probe(
                        state, registry, observations, emit
                    )

                if (
                    thinking_auto
                    and thinking_mode != "enabled"
                    and self._run_looks_hard(state)
                ):
                    thinking_mode = "enabled"
                    state.add_log("Reasoning switched to thinking=enabled (run looks hard).")
                    emit("context", note="thinking switched to enabled")

                if (
                    self.settings.auto_submit_verified
                    and not auto_submit_done
                    and state.candidate_answer
                    and candidate_first_step is not None
                    and state.step > candidate_first_step
                ):
                    # The candidate survived a full step and is grounded: the
                    # model's own submit round-trip is overhead from here.
                    auto_submit_done = True
                    if answer_is_supported(self.manager, state, state.candidate_answer, None):
                        arguments = {"answer": state.candidate_answer}
                        call_id = "auto_submit"
                        state.tool_calls += 1
                        emit("tool_call", call_id=call_id, tool="submit_answer", arguments=arguments, auto=True)
                        submit_result = registry.execute("submit_answer", arguments)
                        emit("tool_result", call_id=call_id, tool="submit_answer", result=submit_result, auto=True)
                        observations.append(
                            Observation(
                                step=state.step,
                                tool="submit_answer",
                                arguments=arguments,
                                result=submit_result,
                            )
                        )
                        if submit_result.get("accepted"):
                            emit(
                                "final",
                                answer=submit_result.get("answer"),
                                confidence=submit_result.get("confidence"),
                                reason="auto_submit_verified",
                            )
                            break
                        state.add_log("Auto-submit was rejected; the agent continues normally.")

                # Skill decisions that depend on the evolving state.
                if use_skills:
                    self._maybe_activate_for_state(state, skill_bundles, emit)

            # --------------------------------------------------------- finalize
            if not state.final_answer:
                self._finalize(state, skill_bundles, trajectory, emit)
        except LLMError as exc:
            error = str(exc)
            emit("error", message=error)
        except Exception as exc:  # never let a browser request crash
            error = f"{type(exc).__name__}: {exc}"
            emit("error", message=error)
        finally:
            if not state.final_answer:
                fallback = state.candidate_answer or "unknown"
                state.finish(fallback, state.confidence)
            duration = round(time.time() - started, 2)
            result = AgentResult(
                record={
                    "id": state.qid,
                    "question": state.question,
                    "answer": state.final_answer or "",
                    "trajectory": trajectory,
                    "tool_calls": state.tool_calls,
                    "total_tokens": state.total_tokens,
                },
                state=state,
                trajectory=trajectory,
                error=error,
                skills=list(state.loaded_skills),
                duration_s=duration,
            )
            emit("state", state=state.to_ui())
            emit(
                "done",
                answer=state.final_answer or "",
                confidence=state.confidence,
                tool_calls=state.tool_calls,
                total_tokens=state.total_tokens,
                duration_s=duration,
                skills=list(state.loaded_skills),
                evidence=state.to_ui()["evidence"],
                error=error,
                trajectory=trajectory,
            )
        return result  # type: ignore[return-value]

    # -------------------------------------------------------------- internals
    def _activate(
        self,
        state: AgentState,
        names: list[str],
        reason: str,
        source: str,
        bundles: list[tuple[str, str]],
        emit: Callable,
    ) -> None:
        for name in names:
            if name in state.loaded_skills:
                continue
            bundle = self.skill_loader.load_bundle(name, self._bundle_limit(name))
            if not bundle:
                continue
            state.loaded_skills.append(name)
            state.skill_reasons[name] = reason
            bundles.append((name, bundle))
            state.add_log(f"Loaded skill `{name}`")
            emit(
                "skill",
                skills=list(state.loaded_skills),
                selected=[name],
                reason=reason,
                source=source,
                name=name,
                preview=bundle[:500],
            )

    def _maybe_activate_for_state(
        self, state: AgentState, bundles: list[tuple[str, str]], emit: Callable
    ) -> None:
        selection = self.selector.select_for_state(state)
        if selection.names:
            self._activate(
                state, selection.names, selection.reason, selection.source, bundles, emit
            )
            emit("state", state=state.to_ui())

    def _bundle_limit(self, name: str) -> int:
        """answer-verification fires mid-run once a candidate exists; a digest
        of its procedure is enough there and saves several thousand tokens."""
        if (
            self.settings.skill_digest
            and name == "answer-verification"
        ):
            return min(self.settings.skill_char_limit, self.settings.verification_skill_chars)
        return self.settings.skill_char_limit

    def _add_usage(self, state: AgentState, response) -> None:
        state.total_tokens += int(response.total_tokens or 0)
        state.prompt_tokens += int(response.prompt_tokens or 0)
        state.completion_tokens += int(response.completion_tokens or 0)

    @staticmethod
    def _run_looks_hard(state: AgentState) -> bool:
        """Upgrade triggers for ``LLM_THINKING=auto``: many independent clues,
        or searches that keep returning nothing new."""
        if "multi-clue-decomposition" in state.loaded_skills:
            return True
        recent = state.search_history[-2:]
        if len(recent) >= 2:
            no_new = all(len(record.result_ids) == 0 for record in recent)
            same = recent[0].result_ids and recent[0].result_ids == recent[1].result_ids
            if no_new or same:
                return True
        return False

    @staticmethod
    def _maybe_extract_candidate(state: AgentState, content: str, settings=None) -> None:
        """Track the first explicit candidate the model states in its thoughts.

        Round-3 post-mortem: the original three-phrase regex NEVER matched
        deepseek-flash's phrasing, so candidates stayed empty, auto-submit
        never fired and the B3 probe fired unconditionally (94/100).  The v2
        pattern (round 4, CANDIDATE_EXTRACT_V2) broadens the lead-ins; the
        grounding check on auto-submit stays the real safety net.
        """
        if getattr(settings, "candidate_extract_v2", False):
            pattern = re.compile(
                r"(?:candidate answer|my answer is|the answer is|likely answer"
                r"|answer)\s*(?:is|:|would be|seems to be)?\s*"
                r"(?:likely|probably)?\s*[:\-]?\s*([^\n]{2,160})",
                re.IGNORECASE,
            )
        else:
            pattern = re.compile(
                r"(?:candidate answer|the answer is|my answer is)\s*[:\-]?\s*([^\n]{2,160})",
                re.IGNORECASE,
            )
        match = pattern.search(content or "")
        if match:
            candidate = clean_answer(match.group(1))
            if candidate and not state.candidate_answer:
                state.set_candidate(candidate)

    def _forced_search(
        self, state: AgentState, registry, observations: list[Observation], emit: Callable
    ) -> None:
        method = (state.default_method or "hybrid").strip().lower()
        if self.settings.forced_query_by_method and method in {"dense", "instruction"}:
            # Semantic retrievers score natural sentences higher than keyword
            # bags; keep the full question for them.
            query = re.sub(r"\s+", " ", state.question).strip()[:300]
        else:
            query = _first_query(state.question)
        call = {
            "id": "forced_search",
            "name": "search",
            "arguments": {
                "query": query,
                "method": state.default_method,
                "top_k": self.settings.retrieval_top_k,
            },
        }
        state.tool_calls += 1
        emit("tool_call", call_id=call["id"], tool="search", arguments=call["arguments"], forced=True)
        result = registry.execute("search", call["arguments"])
        emit("tool_result", call_id=call["id"], tool="search", result=result, forced=True)
        observations.append(
            Observation(step=state.step, tool="search", arguments=call["arguments"], result=result)
        )

    def _conversion_probe(
        self, state: AgentState, registry, observations: list[Observation], emit: Callable
    ) -> bool:
        """Round-3 B3: mechanical conversion assist at half budget.

        The dominant failure on hard questions is not recall (the gold
        document is often already in the result list) but conversion: the
        snippet never shows the decisive span and the document is never
        opened.  Once per run, find_in_document with the question's keywords
        runs over the top unopened results of the latest searches and the
        multi-term hit windows enter the context as real observations.
        The executed finds count as tool calls: they are real executions.
        """
        opened = {doc_id for doc_id, doc in state.visited.items() if doc.opened}
        candidates: list[str] = []
        for record in reversed(state.search_history):
            for doc_id in record.result_ids:
                if doc_id not in opened and doc_id not in candidates:
                    candidates.append(doc_id)
            if len(candidates) >= 3:
                break
        candidates = candidates[:3]
        if not candidates:
            return True  # nothing unopened to probe; do not retry every step
        query = _first_query(state.question)
        injected = 0
        for doc_id in candidates:
            arguments = {"doc_id": doc_id, "query": query, "max_hits": 8}
            state.tool_calls += 1
            call_id = f"conversion_probe_{doc_id}"
            emit("tool_call", call_id=call_id, tool="find_in_document", arguments=arguments, forced=True)
            result = registry.execute("find_in_document", arguments)
            emit("tool_result", call_id=call_id, tool="find_in_document", result=result, forced=True)
            hits = self._multi_term_hits(result, query)
            if "error" not in result and hits:
                observations.append(
                    Observation(
                        step=state.step,
                        tool="find_in_document",
                        arguments=arguments,
                        result={**result, "hits": hits},
                    )
                )
                injected += 1
        state.add_log(
            f"Conversion probe: find_in_document({query!r}) over {len(candidates)} unopened "
            f"doc(s); {injected} with multi-term hits injected into context."
        )
        emit("context", note=f"conversion probe: {injected} doc(s) with keyword hits injected")
        return True

    @staticmethod
    def _multi_term_hits(result: dict, query: str, per_doc: int = 2) -> list[dict]:
        """Hit windows matching >=2 query terms; single-term hits are noise."""
        terms = {
            t.lower() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", query or "")
        }
        scored: list[tuple[int, dict]] = []
        for hit in result.get("hits") or []:
            snippet = (hit.get("snippet") or "").lower()
            matched = sum(1 for term in terms if term in snippet)
            if matched >= 2:
                scored.append((matched, hit))
        scored.sort(key=lambda pair: -pair[0])
        return [hit for _, hit in scored[:per_doc]]

    def _finalize_surface(self, state: AgentState, answer: str) -> str:
        """Round-2 surface alignment for answers that never passed submit.

        The finalize and model_final_text paths skipped the submit tool's
        corpus-surface alignment entirely; here they get expansion-only
        snapping (never a truncation) plus the same typography polish the
        submit path applies.  Every rule is switch-gated and a no-op while
        the round-2 flags are off; abstentions and question echoes are never
        snapped.
        """
        if not answer or answer.lower() == "unknown" or answer.rstrip().endswith("?"):
            return answer
        if self.settings.finalize_snapping:
            snapped = snap_answer_final(self.manager, state, answer, None)
            if snapped != answer:
                state.add_log(f"Finalize answer snapped to corpus surface: {snapped[:100]}")
                answer = snapped
        return surface_polish(answer, verified_texts(self.manager, state, None), self.settings)

    def _finalize(
        self,
        state: AgentState,
        skill_bundles: list[tuple[str, str]],
        trajectory: list[dict],
        emit: Callable,
    ) -> None:
        catalog = self.skill_loader.catalog()
        system = SYSTEM_PROMPT.format(
            skill_catalog="\n".join(f"- {c['name']}: {c['description']}" for c in catalog)
        )
        if self.settings.prompt_fullname_hint:
            system += FULLNAME_RULE
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": "FINAL STRUCTURED STATE\n"
                + state.summary(max_chars=7000)
                + "\n\n"
                + FINALIZE_PROMPT,
            },
        ]
        try:
            # The answer is already implied by the state; hidden reasoning here
            # would only consume the small completion budget and return nothing.
            response = self.llm.chat(
                messages,
                tools=None,
                temperature=0.0,
                max_tokens=500,
                mock_state=state,
                thinking="disabled" if self.settings.llm_thinking else None,
            )
            self._add_usage(state, response)
            emit(
                "assistant",
                content=response.content,
                tool_calls=[],
                tokens={
                    "prompt": response.prompt_tokens,
                    "completion": response.completion_tokens,
                    "total": response.total_tokens,
                },
                finish_reason=response.finish_reason,
                finalization=True,
            )
            answer = clean_answer(response.content)
            if _finalize_answer_invalid(
                answer,
                self.settings.finalize_strict_filter,
                question=state.question,
                echo_filter=self.settings.finalize_echo_filter,
            ):
                answer = ""
        except Exception as exc:
            emit("error", message=f"Finalization failed: {exc}")
            answer = ""
        if not answer:
            # The model sometimes refuses despite the instruction.  Ask once
            # more, forbidding a refusal, so the record always carries a value.
            try:
                forced = self.llm.chat(
                    messages + [{"role": "user", "content": FORCE_ANSWER_PROMPT}],
                    tools=None,
                    temperature=0.3,
                    max_tokens=500,
                    mock_state=state,
                    thinking="disabled" if self.settings.llm_thinking else None,
                )
                self._add_usage(state, forced)
                emit(
                    "assistant",
                    content=forced.content,
                    tool_calls=[],
                    tokens={
                        "prompt": forced.prompt_tokens,
                        "completion": forced.completion_tokens,
                        "total": forced.total_tokens,
                    },
                    finish_reason=forced.finish_reason,
                    finalization=True,
                    forced_answer=True,
                )
                answer = clean_answer(forced.content)
                if _finalize_answer_invalid(
                    answer,
                    self.settings.finalize_strict_filter,
                    question=state.question,
                    echo_filter=self.settings.finalize_echo_filter,
                ):
                    answer = ""
            except Exception as exc:
                emit("error", message=f"Finalisation retry failed: {exc}")
        if not answer:
            # Never emit an empty answer: the prediction file must carry a
            # value for every question.  An explicit abstention is honest and
            # keeps the record schema complete.
            answer = state.candidate_answer or "unknown"
        answer = self._finalize_surface(state, answer)
        state.finish(answer, state.confidence)
        emit("final", answer=answer, confidence=state.confidence, reason="budget_exhausted")

    @property
    def last_result(self) -> AgentResult | None:
        return getattr(self, "_last_result", None)


def _first_query(question: str) -> str:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", question or "")
    stop = {
        "the", "a", "an", "and", "or", "of", "in", "on", "who", "what", "was",
        "were", "is", "are", "for", "to", "by", "with", "that", "this", "their",
        "they", "it", "its", "as", "at", "from", "which", "when", "where", "how",
        "did", "does", "do", "had", "has", "have", "not", "but", "also",
    }
    picked = [w for w in words if w.lower() not in stop]
    return " ".join(picked[:8]) or (question or "")[:100]
