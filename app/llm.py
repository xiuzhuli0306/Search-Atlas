"""LLM backends: the official DeepSeek API and a deterministic mock.

The real client is a thin OpenAI-compatible wrapper.  The mock client lets the
whole web application, tool loop and evaluation pipeline be exercised without
an API key; it is never used for a real submission unless explicitly allowed.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from config import Settings


class LLMError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = "{}"


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    finish_reason: str = ""

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


def _parse_arguments(raw: str) -> tuple[dict, str | None]:
    if not raw:
        return {}, None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, None
        return {"value": parsed}, None
    except Exception:
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed, None
            except Exception:
                pass
        return {}, f"Could not parse tool arguments: {raw[:200]}"


class LLMClient:
    def __init__(self, settings: Settings):
        if not settings.llm_api_key:
            raise LLMError(
                "No API key configured. Set DEEPSEEK_API_KEY (or LLM_API_KEY) "
                "in the environment or in code/.env."
            )
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover
            raise LLMError("The openai package is required. Run: pip install -r requirements.txt") from exc
        self.settings = settings
        self.is_mock = False
        self.client = OpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.request_timeout,
            max_retries=0,
        )

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | None = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        mock_state=None,
        thinking: str | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.settings.llm_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        mode = (thinking or self.settings.llm_thinking or "").lower()
        if mode in {"disabled", "off", "none"}:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        elif mode in {"enabled", "on"}:
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

        last_error: Exception | None = None
        last_response: LLMResponse | None = None
        retry_tokens = 0
        for attempt in range(3):
            try:
                raw = self.client.chat.completions.create(**kwargs)
                response = self._convert(raw)
                last_response = response
                # Reasoning models can spend the whole completion budget on
                # hidden reasoning, returning finish_reason=length with no
                # visible content and no tool call.  Retry with a larger budget
                # instead of ending the run with an empty answer.
                if (
                    response.finish_reason == "length"
                    and not response.tool_calls
                    and not response.content.strip()
                    and kwargs["max_tokens"] < 32768
                ):
                    retry_tokens += response.total_tokens
                    kwargs["max_tokens"] = min(32768, kwargs["max_tokens"] * 2)
                    continue
                if retry_tokens:
                    response.total_tokens += retry_tokens
                return response
            except Exception as exc:  # API errors, timeouts, rate limits
                last_error = exc
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        if last_response is not None:
            # Every attempt was consumed by the empty-length retry: return the
            # last response instead of turning it into a transport error.
            last_response.total_tokens += retry_tokens
            return last_response
        raise LLMError(f"LLM request failed after 3 attempts: {last_error}")

    def _convert(self, raw) -> LLMResponse:
        choice = raw.choices[0]
        message = choice.message
        calls: list[ToolCall] = []
        for index, call in enumerate(getattr(message, "tool_calls", None) or []):
            arguments, _ = _parse_arguments(call.function.arguments)
            calls.append(
                ToolCall(
                    id=call.id or f"call_{index}",
                    name=call.function.name,
                    arguments=arguments,
                    raw_arguments=call.function.arguments or "{}",
                )
            )
        usage = getattr(raw, "usage", None)
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion = int(getattr(usage, "completion_tokens", 0) or 0)
        total = int(getattr(usage, "total_tokens", 0) or (prompt + completion))
        return LLMResponse(
            content=message.content or "",
            tool_calls=calls,
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=total,
            model=getattr(raw, "model", self.settings.llm_model),
            finish_reason=getattr(choice, "finish_reason", "") or "",
        )


class MockLLMClient:
    """A scripted agent used when no API key is present.

    It exercises the same tool loop as the real model: search -> open -> find
    -> submit.  Answers are prefixed with ``MOCK`` so they can never be
    mistaken for a real prediction.
    """

    is_mock = True

    def __init__(self, settings: Settings):
        self.settings = settings
        self.calls = 0

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: str | None = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
        mock_state=None,
        thinking: str | None = None,
    ) -> LLMResponse:
        self.calls += 1
        prompt_tokens = max(80, sum(len(str(m.get("content", ""))) for m in messages) // 4)
        completion_tokens = 60
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

        state = mock_state
        question = getattr(state, "question", "") if state else ""
        step = getattr(state, "step", 0) if state else 0
        visited = getattr(state, "visited", {}) if state else {}
        opened = [d for d in visited.values() if getattr(d, "opened", False)]
        top_doc = next(iter(visited), None)

        if tools and step <= 1:
            query = question
            sub = getattr(state, "sub_queries", []) if state else []
            if sub:
                query = sub[0]
            call = ToolCall(
                id="mock_search",
                name="search",
                arguments={
                    "query": query[:300],
                    "method": getattr(state, "default_method", "hybrid"),
                    "top_k": 8,
                },
            )
            return LLMResponse(
                content="I will begin with a broad hybrid search, then inspect the most promising documents.",
                tool_calls=[call],
                **usage,
            )

        if tools and step == 2 and top_doc:
            doc = visited[top_doc]
            call = ToolCall(
                id="mock_open",
                name="open_document",
                arguments={"doc_id": doc.doc_id, "start": 0, "max_chars": 3200},
            )
            return LLMResponse(
                content=f"I will open document {doc.doc_id} to verify the first clue.",
                tool_calls=[call],
                **usage,
            )

        if tools and step == 3 and top_doc:
            call = ToolCall(
                id="mock_find",
                name="find_in_document",
                arguments={"doc_id": top_doc, "query": _keywords(question), "max_hits": 5},
            )
            return LLMResponse(
                content="I will locate the relevant passage inside the document.",
                tool_calls=[call],
                **usage,
            )

        if tools and step >= 4:
            evidence = []
            if top_doc:
                evidence.append({"doc_id": top_doc, "quote": "mock evidence excerpt"})
            call = ToolCall(
                id="mock_submit",
                name="submit_answer",
                arguments={
                    "answer": "MOCK MODE: no API key configured, so no real answer was produced.",
                    "confidence": 0.0,
                    "evidence": evidence,
                },
            )
            return LLMResponse(
                content="The mock run collected a document but cannot reason about it without the real LLM.",
                tool_calls=[call],
                **usage,
            )

        return LLMResponse(
            content="MOCK MODE: set DEEPSEEK_API_KEY to run the real search agent.",
            **usage,
        )


def _keywords(text: str) -> str:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text or "")
    stop = {"the", "a", "an", "and", "or", "of", "in", "on", "who", "what", "was", "were", "is", "are", "for", "to", "by", "with", "that", "this", "their", "they"}
    picked = [w for w in words if w.lower() not in stop]
    return " ".join(picked[:8]) or (text or "")[:80]


def build_llm(settings: Settings):
    if settings.mock_llm:
        if settings.require_real_llm:
            raise LLMError("REQUIRE_REAL_LLM is set but no API key is configured.")
        return MockLLMClient(settings)
    return LLMClient(settings)
