"""Shared application runtime."""
from __future__ import annotations

import threading
import time

from app.agent.loop import SearchAgent
from app.agent.state import AgentState
from app.dataset import dataset_summary
from app.llm import LLMError, build_llm
from app.retrieval.unified import RetrieverManager
from app.skills.loader import SkillLoader
from app.tools.registry import build_registry
from config import Settings


class SystemRuntime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.started_at = time.time()
        self.skill_loader = SkillLoader(settings.skills_dir)
        self.manager = RetrieverManager(settings)
        self.llm = None
        self.llm_error: str | None = None
        self._llm_lock = threading.Lock()
        self.warmup_state: dict[str, str] = {}
        self.warmup_done = False
        self._init_llm()

    def start_warmup(self) -> threading.Thread | None:
        """Preload retrievers in the background (web startup only)."""
        if not self.settings.warmup_retrievers or self.warmup_done:
            return None

        def run() -> None:
            try:
                self.warmup_state = self.manager.warmup()
            finally:
                self.warmup_done = True

        thread = threading.Thread(target=run, name="retriever-warmup", daemon=True)
        thread.start()
        return thread

    def _init_llm(self) -> None:
        try:
            self.llm = build_llm(self.settings)
            self.llm_error = None
        except LLMError as exc:
            self.llm = None
            self.llm_error = str(exc)

    def ensure_llm(self):
        if self.llm is None:
            with self._llm_lock:
                self._init_llm()
        if self.llm is None:
            raise LLMError(self.llm_error or "LLM is not configured.")
        return self.llm

    def make_agent(self) -> SearchAgent:
        return SearchAgent(
            settings=self.settings,
            manager=self.manager,
            skill_loader=self.skill_loader,
            llm=self.ensure_llm(),
        )

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        state = AgentState(question="_status_")
        registry = build_registry(self.manager, state)
        retrieval = self.manager.status()
        datasets = dataset_summary(self.settings)
        public = self.settings.public_status()
        public.update(
            {
                "ready": self.llm is not None,
                "error": self.llm_error,
                "mock": bool(getattr(self.llm, "is_mock", False)),
            }
        )
        return {
            "app": {
                "name": "Skill-Augmented Search Agent",
                "course": "COMP5423 Natural Language Processing",
                "version": "1.0",
                "uptime_s": round(time.time() - self.started_at, 1),
            },
            "llm": public,
            "retrieval": retrieval,
            "skills": [skill.summary() for skill in self.skill_loader.all()],
            "skill_catalog": self.skill_loader.catalog(),
            "tools": registry.describe(),
            "datasets": datasets,
            "runtime": {
                "device": self.settings.retriever_device,
                "max_context_chars": self.settings.max_context_chars,
                "summarize_context": self.settings.summarize_context,
                "warmup_done": self.warmup_done,
                "warmup": self.warmup_state,
            },
        }

    def skill_detail(self, name: str) -> dict | None:
        skill = self.skill_loader.get(name)
        if not skill:
            return None
        return {
            **skill.summary(),
            "markdown": skill.skill_md,
            "references": [
                {
                    "name": path.name,
                    "content": path.read_text(encoding="utf-8", errors="replace"),
                }
                for path in skill.references
            ],
        }
