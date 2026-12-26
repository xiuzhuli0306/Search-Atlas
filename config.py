"""Central configuration for the skill-augmented search agent.

Every path is resolved relative to the ``code/`` directory so the project can be
moved as a whole. Secrets are read from environment variables (or ``.env``)
only; they are never written into the repository.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is convenient but not required
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:  # pragma: no cover - optional dependency
    pass


BASE_DIR = Path(__file__).resolve().parent


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_rrf_weights(raw: str) -> dict[str, float]:
    """Parse ``RRF_WEIGHTS`` ("sparse,dense,instruction") into a method map."""
    keys = ("sparse", "dense", "instruction")
    values: list[str] = [part.strip() for part in (raw or "").split(",") if part.strip()]
    weights: dict[str, float] = {}
    for key, value in zip(keys, values):
        try:
            weights[key] = float(value)
        except ValueError:
            continue
    return weights


@dataclass
class Settings:
    # ------------------------------------------------------------------ paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    corpus_dir: Path = BASE_DIR / "data" / "corpus"
    validation_dir: Path = BASE_DIR / "data" / "validation"
    indexes_dir: Path = BASE_DIR / "indexes"
    skills_dir: Path = BASE_DIR / "skills"
    static_dir: Path = BASE_DIR / "static"
    runs_dir: Path = BASE_DIR / "runs"
    models_dir: Path = BASE_DIR / "models"

    # ------------------------------------------------------------------- llm
    llm_api_key: str = field(default_factory=lambda: _env("DEEPSEEK_API_KEY") or _env("LLM_API_KEY"))
    llm_base_url: str = field(
        default_factory=lambda: _env("DEEPSEEK_BASE_URL") or _env("LLM_BASE_URL") or "https://api.deepseek.com"
    )
    llm_model: str = field(
        default_factory=lambda: _env("DEEPSEEK_MODEL") or _env("LLM_MODEL") or "deepseek-flash"
    )
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.15))
    llm_max_tokens: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 4096))
    # Optional provider-specific reasoning switch.  Empty (the default) sends
    # no extra_body, so the client stays portable across OpenAI-compatible
    # providers.  Set "enabled" or "disabled" for DeepSeek's hybrid models: a
    # long hidden-reasoning trace costs completion budget but markedly improves
    # multi-clue tool discipline (measured on the validation set).
    # "auto" (stage 3): start disabled, switch to enabled once the run looks
    # hard (multi-clue skill routed, or two fruitless searches in a row).
    llm_thinking: str = field(default_factory=lambda: (_env("LLM_THINKING") or "").lower())
    request_timeout: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT", 180.0))

    # ``auto`` uses the real API when a key is present and a deterministic mock
    # otherwise. ``mock`` is useful for UI development without spending tokens.
    llm_mode: str = field(
        default_factory=lambda: (_env("AGENT_LLM_MODE") or ("mock" if not (_env("DEEPSEEK_API_KEY") or _env("LLM_API_KEY")) else "api")).lower()
    )
    require_real_llm: bool = field(default_factory=lambda: _env_bool("REQUIRE_REAL_LLM", False))

    # ----------------------------------------------------------------- agent
    max_steps: int = field(default_factory=lambda: _env_int("AGENT_MAX_STEPS", 12))
    max_tool_calls_per_step: int = field(default_factory=lambda: _env_int("AGENT_MAX_TOOL_CALLS_PER_STEP", 3))
    retrieval_top_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 8))
    # 20000 (stage 3): the 26k budget mostly fed long URLs and eighth-ranked
    # snippets the model never acted on.  Set 26000 to restore the old size.
    max_context_chars: int = field(default_factory=lambda: _env_int("AGENT_MAX_CONTEXT_CHARS", 20000))
    observation_char_limit: int = field(default_factory=lambda: _env_int("AGENT_OBSERVATION_CHARS", 2400))
    skill_char_limit: int = field(default_factory=lambda: _env_int("AGENT_SKILL_CHARS", 7000))
    # ------------------------------------------- adaptive budget (stage 3)
    # Hard questions die at the step ceiling without ever submitting (report
    # §4.5(3): 23/100 test questions).  With no candidate by the check step
    # the budget extends once — extra tokens land only on hard questions.
    adaptive_steps: bool = field(default_factory=lambda: _env_bool("ADAPTIVE_STEPS", True))
    adaptive_check_step: int = field(default_factory=lambda: _env_int("AGENT_ADAPTIVE_CHECK_STEP", 10))
    extended_steps: int = field(default_factory=lambda: _env_int("AGENT_EXTENDED_STEPS", 16))
    # Once a candidate has survived a step AND passes the grounding check,
    # the loop submits it through the tool layer directly — the model's own
    # submit round-trip (1-2 LLM calls) is pure overhead at that point.
    auto_submit_verified: bool = field(default_factory=lambda: _env_bool("AUTO_SUBMIT_VERIFIED", True))
    # ------------------------------------------- staged skills (stage 3)
    # Full skill bundles for the opening steps, then a short structural digest
    # (headings + checklist lines) — the full procedure is already in the
    # transcript's early context.
    staged_skills: bool = field(default_factory=lambda: _env_bool("STAGED_SKILLS", True))
    skill_digest_steps: int = field(default_factory=lambda: _env_int("SKILL_DIGEST_STEPS", 2))
    skill_digest_chars: int = field(default_factory=lambda: _env_int("SKILL_DIGEST_CHARS", 500))
    # --------------------------------------- observation tightening (stage 3)
    # Search observations: fewer results, shorter snippets, domain-only URLs.
    observation_tight: bool = field(default_factory=lambda: _env_bool("OBSERVATION_TIGHT", True))
    search_observation_results: int = field(default_factory=lambda: _env_int("SEARCH_OBS_RESULTS", 6))
    search_snippet_chars: int = field(default_factory=lambda: _env_int("SEARCH_SNIPPET_CHARS", 260))
    # The initial skill route is capped at one skill: routing two raised
    # tokens by ~23% and cost one EM on the validation set.  State-triggered
    # skills (search-recovery, answer-verification) are unaffected.
    router_max_skills: int = field(default_factory=lambda: _env_int("ROUTER_MAX_SKILLS", 1))
    # answer-verification still fires mid-run, but only a digest-size bundle
    # is injected (the full 7k procedure is overkill once a candidate exists).
    skill_digest: bool = field(default_factory=lambda: _env_bool("SKILL_DIGEST", True))
    verification_skill_chars: int = field(
        default_factory=lambda: _env_int("AGENT_VERIFICATION_SKILL_CHARS", 1200)
    )
    summarize_context: bool = field(default_factory=lambda: _env_bool("AGENT_SUMMARIZE_CONTEXT", True))

    # ------------------------------------------------------------- retrieval
    # BM25 with an AND query first: multi-clue queries where every keyword
    # should hit retrieve a much cleaner pool.  Falls back to the OR query
    # when the AND result count is below the caller's top_k.
    bm25_and_first: bool = field(default_factory=lambda: _env_bool("BM25_AND_FIRST", True))
    # Replace a grounded answer with the minimal corpus-identical span that
    # covers all of its terms (fixes surface-form misses such as a dropped
    # middle name).  Pure post-processing: no extra calls or tokens.
    answer_snapping: bool = field(default_factory=lambda: _env_bool("ANSWER_SNAPPING", True))
    # ------------------------------------ round-2/4 surface fixes
    # Round-4 gate (2026-11-20, docs/第四轮优化-实验报告.md): the S-track
    # surface bundle passed — counterfactual 0.63->0.67 (fix 149/584/720/854,
    # break 0), all four held again in the live r4 run, curly +1 on r4
    # surfaces with zero breaks.  These five are now the frozen defaults;
    # the r4-final sweep preset reproduces them explicitly.
    # Expansion-only snapping for the finalize/model_final_text side paths
    # (r2 flag, NOT part of the round-4 bundle: never in a passing gate).
    finalize_snapping: bool = field(default_factory=lambda: _env_bool("FINALIZE_SNAPPING", False))
    # Typography whitelist: map em-dashes etc. to spaces, drop curly quotes.
    snap_typo_map: bool = field(default_factory=lambda: _env_bool("SNAP_TYPO_MAP", True))
    # Join "37 kg" -> "37kg" when the joined form occurs in a verified text.
    snap_unit_join: bool = field(default_factory=lambda: _env_bool("SNAP_UNIT_JOIN", True))
    # Prefer curly apostrophes between letters.  Round 5 (2026-11-20): OFF by
    # default — replay-proven net -1/200 (val2 self-broke 580/1008 where the
    # submitted straight apostrophes already matched gold; val1 +1).  Gold
    # mixes straight/curly forms; per-question coin flip, no positive
    # expectation.  The r4-final preset still pins it on for reproduction.
    snap_curly_apos: bool = field(default_factory=lambda: _env_bool("SNAP_CURLY_APOS", False))
    # Finalize snapping may also probe the first chunk of seen-but-unopened docs.
    snap_rescue_probe: bool = field(default_factory=lambda: _env_bool("SNAP_RESCUE_PROBE", False))
    snap_rescue_k: int = field(default_factory=lambda: _env_int("SNAP_RESCUE_K", 3))
    # Finalize blanks refusal-shaped and question-echo answers (they fall
    # through to the FORCE retry / candidate fallback chain).
    finalize_strict_filter: bool = field(default_factory=lambda: _env_bool("FINALIZE_STRICT_FILTER", False))
    # Append the full-name rule to the system prompt.
    prompt_fullname_hint: bool = field(default_factory=lambda: _env_bool("PROMPT_FULLNAME_HINT", False))
    # Round 3 / B3: once per run, when half the step budget is gone with no
    # candidate answer, automatically run find_in_document (question keywords)
    # over the top unopened results of the latest searches and inject the
    # multi-term hit windows as observations.  Targets the dominant failure
    # mode (conversion, not recall: 14/26 budget-exhausted validation
    # questions had gold inside the current top-8 results).  Default ON since
    # the round-3 gate (0.63 measured, docs/第三轮优化-实验报告.md §5).
    conversion_probe: bool = field(default_factory=lambda: _env_bool("CONVERSION_PROBE", True))
    # -------------------------------------------- round-4 surface/candidate fixes
    # The S-track verbatim guard passed its gate (see the round-4 report) and
    # is now default ON; the C-track switches below failed their gate (no
    # measurable benefit: thinking models put no candidate phrasing in
    # content, auto-submit stayed 0/100) and stay default OFF.
    # S2/S3 verbatim guard: keep the model's own answer when it already occurs
    # word-for-word in a verified text — no minimal-span replacement in either
    # direction (fixes the 584 truncation, blocks over-expansion).
    snap_verbatim_keep: bool = field(default_factory=lambda: _env_bool("SNAP_VERBATIM_KEEP", True))
    # Round 5 / S5b: snapping may never replace an answer with a strict
    # substring of itself (pure truncation of material the agent had).
    snap_no_substring: bool = field(default_factory=lambda: _env_bool("SNAP_NO_SUBSTRING", False))
    # C-a: broadened candidate-answer extraction + rejected submits count as
    # candidates, waking up auto-submit / answer-verification.
    candidate_extract_v2: bool = field(default_factory=lambda: _env_bool("CANDIDATE_EXTRACT_V2", False))
    # C-c: blank finalize answers whose content words all come from the question.
    finalize_echo_filter: bool = field(default_factory=lambda: _env_bool("FINALIZE_ECHO_FILTER", False))
    # --------------------------------------------------- reranker (stage 2)
    rerank_enable: bool = field(default_factory=lambda: _env_bool("RERANK_ENABLE", True))
    # Local model directory (see scripts/download_reranker.py); a HuggingFace
    # hub id also works and downloads on first use.
    rerank_model: str = field(
        default_factory=lambda: _env(
            "RERANK_MODEL", str(BASE_DIR / "models" / "bge-reranker-v2-m3")
        )
    )
    rerank_device: str = field(default_factory=lambda: _env("RERANK_DEVICE", "auto"))
    # Fusion pool size and how many of the fused candidates are reranked.
    rerank_pool: int = field(default_factory=lambda: _env_int("RERANK_POOL", 40))
    rerank_candidates: int = field(default_factory=lambda: _env_int("RERANK_CANDIDATES", 20))
    rerank_max_length: int = field(default_factory=lambda: _env_int("RERANK_MAX_LENGTH", 512))
    rerank_batch_size: int = field(default_factory=lambda: _env_int("RERANK_BATCH_SIZE", 16))
    # Speed guard: only rerank when the three retrievers disagree on rank 1.
    rerank_disagree_only: bool = field(
        default_factory=lambda: _env_bool("RERANK_DISAGREE_ONLY", False)
    )
    # ------------------------------------------------------- RRF (stage 2)
    # Per-method RRF weights "sparse,dense,instruction".  Frozen from the
    # 10-question validation A/B (2026-11-17): 1.0/1.2/0.9 matched the best
    # EM (0.7 vs 0.6 baseline) with slightly better efficiency than uniform.
    rrf_weights: dict[str, float] = field(
        default_factory=lambda: _parse_rrf_weights(
            _env("RRF_WEIGHTS", "1.0,1.2,0.9")
        )
    )
    # Optional flat bonus added to any retriever's rank-1 document.
    rrf_top1_bonus: float = field(default_factory=lambda: _env_float("RRF_TOP1_BONUS", 0.0))
    sparse_db: Path = BASE_DIR / "indexes" / "docstore.sqlite3"
    bge_dir: Path = BASE_DIR / "indexes" / "bge"
    qwen_dir: Path = BASE_DIR / "indexes" / "qwen"
    bge_model: str = field(
        default_factory=lambda: _env("BGE_MODEL", str(BASE_DIR / "models" / "bge-base-en-v1.5"))
    )
    qwen_model: str = field(
        default_factory=lambda: _env("QWEN_EMBEDDING_MODEL", str(BASE_DIR / "models" / "Qwen3-Embedding-0.6B"))
    )
    retriever_device: str = field(default_factory=lambda: _env("RETRIEVER_DEVICE", "auto"))
    bge_batch_size: int = field(default_factory=lambda: _env_int("BGE_BATCH_SIZE", 64))
    bge_max_length: int = field(default_factory=lambda: _env_int("BGE_MAX_LENGTH", 256))
    warmup_retrievers: bool = field(default_factory=lambda: _env_bool("AGENT_WARMUP_RETRIEVERS", True))

    # -------------------------------------------------------------- web app
    host: str = field(default_factory=lambda: _env("APP_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("APP_PORT", 8000))
    cors_origins: tuple[str, ...] = ("http://127.0.0.1:8000", "http://localhost:8000")

    # --------------------------------------------- search-tool behaviour
    # When hybrid returns nothing usable, retry inside the tool with a quoted
    # proper-noun/number phrase on the sparse index (no extra tool call).
    phrase_fallback: bool = field(default_factory=lambda: _env_bool("PHRASE_FALLBACK", True))
    # A hybrid result whose best fused score is below this counts as "no
    # usable hit" for the phrase fallback (3-way RRF max is ~0.049).
    phrase_fallback_max_score: float = field(
        default_factory=lambda: _env_float("PHRASE_FALLBACK_MAX_SCORE", 0.02)
    )
    # Reject an exact repeat of a previous query+method with a rephrase hint
    # instead of returning the same documents again.
    search_duplicate_block: bool = field(
        default_factory=lambda: _env_bool("SEARCH_DUPLICATE_BLOCK", True)
    )
    # The forced first search uses keyword queries for sparse/hybrid but the
    # full sentence for the semantic retrievers, which prefer natural text.
    forced_query_by_method: bool = field(
        default_factory=lambda: _env_bool("FORCED_QUERY_BY_METHOD", True)
    )
    # Reading enforcement: pause search after this many searches with zero
    # opened documents, and auto-open the top result once the agent has
    # ignored that many pauses.  Defaults keep the validated 6/2 behaviour.
    search_pause_min_searches: int = field(
        default_factory=lambda: _env_int("SEARCH_PAUSE_MIN_SEARCHES", 6)
    )
    search_pause_auto_open: int = field(
        default_factory=lambda: _env_int("SEARCH_PAUSE_AUTO_OPEN", 2)
    )

    @property
    def mock_llm(self) -> bool:
        if self.llm_mode == "mock":
            return True
        return not bool(self.llm_api_key)

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.corpus_dir,
            self.indexes_dir,
            self.runs_dir,
            self.models_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def public_status(self) -> dict:
        """Configuration safe to send to the browser."""
        return {
            "llm_model": self.llm_model,
            "llm_base_url": self.llm_base_url,
            "llm_configured": bool(self.llm_api_key),
            "llm_mode": "mock" if self.mock_llm else "api",
            "llm_thinking": self.llm_thinking,
            "max_steps": self.max_steps,
            "retrieval_top_k": self.retrieval_top_k,
            "max_context_chars": self.max_context_chars,
        }


settings = Settings()
settings.ensure_dirs()
