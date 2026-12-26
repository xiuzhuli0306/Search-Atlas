"""Background batch runs over validation / test question files."""
from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app.answer import exact_match
from app.dataset import load_dataset
from app.runtime import SystemRuntime
from config import Settings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    id: str
    dataset: str
    path: str
    status: str = "queued"
    total: int = 0
    completed: int = 0
    correct: int = 0
    scored: int = 0
    tool_calls: int = 0
    total_tokens: int = 0
    created_at: str = field(default_factory=_now)
    started_at: float | None = None
    finished_at: float | None = None
    options: dict = field(default_factory=dict)
    results: list[dict] = field(default_factory=list)
    error: str | None = None
    cancelled: bool = False
    events: list[dict] = field(default_factory=list)
    subscribers: list[queue.Queue] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    predictions_path: Path | None = None
    run_dir: Path | None = None

    @property
    def em(self) -> float | None:
        # Test questions carry no gold answer, so EM is undefined there.
        if not self.scored:
            return None
        return round(self.correct / self.scored, 4)

    def summary(self) -> dict:
        elapsed = None
        if self.started_at:
            end = self.finished_at or time.time()
            elapsed = round(end - self.started_at, 1)
        return {
            "id": self.id,
            "dataset": self.dataset,
            "path": self.path,
            "status": self.status,
            "total": self.total,
            "completed": self.completed,
            "correct": self.correct,
            "scored": self.scored,
            "em": self.em,
            "tool_calls": self.tool_calls,
            "total_tokens": self.total_tokens,
            "avg_tool_calls": round(self.tool_calls / self.completed, 2) if self.completed else 0.0,
            "avg_tokens": round(self.total_tokens / self.completed, 1) if self.completed else 0.0,
            "created_at": self.created_at,
            "elapsed_s": elapsed,
            "options": self.options,
            "error": self.error,
            "cancelled": self.cancelled,
        }


class JobManager:
    def __init__(self, settings: Settings, runtime: SystemRuntime):
        self.settings = settings
        self.runtime = runtime
        self.runs_dir = settings.runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ start
    def start(
        self,
        dataset: str,
        path: str | None,
        limit: int | None,
        offset: int,
        method: str,
        max_steps: int,
        use_skills: bool,
    ) -> Job:
        if not self.runtime.manager.available_methods():
            raise ValueError(
                "No retrieval index is available. Run: python scripts/build_indexes.py"
            )
        if dataset == "test" and getattr(self.runtime.llm, "is_mock", True):
            raise ValueError(
                "Test predictions require the real LLM. Set DEEPSEEK_API_KEY before running the test set."
            )

        questions, resolved_path = load_dataset(self.settings, dataset, path)
        if not questions:
            raise ValueError(
                f"No questions found for dataset '{dataset}'"
                + (f" at {resolved_path}" if resolved_path else ".")
            )
        offset = max(0, int(offset or 0))
        questions = questions[offset:]
        if limit:
            questions = questions[: max(1, int(limit))]

        job_id = f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        run_dir = self.runs_dir / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            id=job_id,
            dataset=dataset,
            path=str(resolved_path),
            total=len(questions),
            options={
                "method": method,
                "max_steps": max_steps,
                "use_skills": use_skills,
                "offset": offset,
                "limit": limit,
                "llm_mode": "mock" if getattr(self.runtime.llm, "is_mock", False) else "api",
                "llm_model": self.settings.llm_model,
            },
            predictions_path=run_dir / "predictions.jsonl",
            run_dir=run_dir,
        )
        job.predictions_path.touch()
        with self._lock:
            self._jobs[job.id] = job
        thread = threading.Thread(
            target=self._run, args=(job, questions), name=f"job-{job_id}", daemon=True
        )
        thread.start()
        return job

    def _run(self, job: Job, questions: list[dict]) -> None:
        job.status = "running"
        job.started_at = time.time()
        self._publish(
            job,
            {
                "type": "job_start",
                "job_id": job.id,
                "dataset": job.dataset,
                "total": job.total,
                "options": job.options,
            },
        )
        try:
            assert job.predictions_path is not None
            with open(job.predictions_path, "w", encoding="utf-8") as out:
                for index, item in enumerate(questions):
                    if job.cancel_event.is_set():
                        job.cancelled = True
                        job.status = "cancelled"
                        break
                    qid = str(item.get("id", index))
                    question = item.get("question", "")
                    self._publish(
                        job,
                        {
                            "type": "question_start",
                            "index": index,
                            "id": qid,
                            "question": question,
                        },
                    )
                    started = time.time()
                    error = None
                    try:
                        agent = self.runtime.make_agent()
                        result = agent.run(
                            question=question,
                            qid=qid,
                            method=job.options.get("method", "hybrid"),
                            max_steps=job.options.get("max_steps"),
                            use_skills=job.options.get("use_skills", True),
                        )
                        record = result.record
                        error = result.error
                        skills = result.skills
                        duration = result.duration_s
                    except Exception as exc:  # keep the batch alive
                        record = {
                            "id": qid,
                            "question": question,
                            "answer": "",
                            "trajectory": [],
                            "tool_calls": 0,
                            "total_tokens": 0,
                        }
                        error = f"{type(exc).__name__}: {exc}"
                        skills = []
                        duration = round(time.time() - started, 2)

                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    gold = item.get("answer", "")
                    em = exact_match(record.get("answer", ""), gold) if gold else None
                    job.completed += 1
                    if em is not None:
                        job.scored += 1
                        job.correct += int(bool(em))
                    job.tool_calls += int(record.get("tool_calls", 0) or 0)
                    job.total_tokens += int(record.get("total_tokens", 0) or 0)
                    summary = {
                        "index": index,
                        "id": qid,
                        "question": question,
                        "answer": record.get("answer", ""),
                        "gold": gold,
                        "em": em,
                        "tool_calls": record.get("tool_calls", 0),
                        "total_tokens": record.get("total_tokens", 0),
                        "duration_s": duration,
                        "skills": skills,
                        "error": error,
                        "trajectory": record.get("trajectory", []),
                    }
                    job.results.append(summary)
                    self._publish(
                        job,
                        {
                            "type": "question_done",
                            "index": index,
                            "id": qid,
                            "result": summary,
                            "completed": job.completed,
                            "total": job.total,
                            "em": job.em,
                        },
                    )
                    self._publish(
                        job,
                        {
                            "type": "progress",
                            "completed": job.completed,
                            "total": job.total,
                            "correct": job.correct,
                            "em": job.em,
                            "tool_calls": job.tool_calls,
                            "total_tokens": job.total_tokens,
                        },
                    )

            if not job.cancelled:
                job.status = "completed"
            job.finished_at = time.time()
            self._write_run_file(job)
            self._publish(job, {"type": "job_done", "job": job.summary()})
        except Exception as exc:
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            job.finished_at = time.time()
            self._write_run_file(job)
            self._publish(job, {"type": "job_error", "message": job.error, "job": job.summary()})

    # ------------------------------------------------------------------- read
    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [job.summary() for job in jobs]

    def result(self, job_id: str) -> dict | None:
        job = self.get(job_id)
        if not job:
            return None
        return {
            "job": job.summary(),
            "results": job.results,
        }

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job.status not in {"queued", "running"}:
            return False
        job.cancel_event.set()
        job.status = "cancelling"
        return True

    # ------------------------------------------------------------------ events
    def subscribe(self, job_id: str) -> tuple[Job, list[dict], queue.Queue] | None:
        job = self.get(job_id)
        if not job:
            return None
        subscriber: queue.Queue = queue.Queue()
        with job.lock:
            backlog = list(job.events)
            job.subscribers.append(subscriber)
        return job, backlog, subscriber

    def unsubscribe(self, job: Job, subscriber: queue.Queue) -> None:
        with job.lock:
            if subscriber in job.subscribers:
                job.subscribers.remove(subscriber)

    def _publish(self, job: Job, event: dict) -> None:
        event.setdefault("timestamp", _now())
        with job.lock:
            job.events.append(event)
            # Keep memory bounded for very large runs; predictions and results
            # hold the durable copy.
            if len(job.events) > 5000:
                del job.events[:1000]
            subscribers = list(job.subscribers)
        for subscriber in subscribers:
            subscriber.put(event)

    def _write_run_file(self, job: Job) -> None:
        if not job.run_dir:
            return
        payload = {
            "job": job.summary(),
            "results": [
                {key: value for key, value in item.items() if key != "trajectory"}
                for item in job.results
            ],
        }
        try:
            (job.run_dir / "run.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
