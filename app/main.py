"""FastAPI web application for the skill-augmented search agent."""
from __future__ import annotations

import json
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.dataset import dataset_summary, load_questions, validation_path
from app.jobs import JobManager
from app.llm import LLMError
from app.runtime import SystemRuntime
from config import settings


runtime: SystemRuntime | None = None
jobs: JobManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime, jobs
    runtime = SystemRuntime(settings)
    jobs = JobManager(settings, runtime)
    app.state.runtime = runtime
    app.state.jobs = jobs
    runtime.start_warmup()
    yield


app = FastAPI(
    title="Skill-Augmented Search Agent",
    description="COMP5423 group project: BrowseComp-Plus deep-search agent",
    version="1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


# --------------------------------------------------------------------- models
class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    qid: str = ""
    method: str = "hybrid"
    max_steps: int | None = Field(default=None, ge=1, le=30)
    use_skills: bool = True


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    method: str = "hybrid"
    top_k: int = Field(default=8, ge=1, le=20)


class RunRequest(BaseModel):
    dataset: str = "validation"
    path: str | None = None
    limit: int | None = Field(default=None, ge=1, le=200)
    offset: int = Field(default=0, ge=0)
    method: str = "hybrid"
    max_steps: int | None = Field(default=None, ge=1, le=30)
    use_skills: bool = True


# --------------------------------------------------------------------- helpers
def get_runtime() -> SystemRuntime:
    if runtime is None:
        raise HTTPException(status_code=503, detail="Runtime is still starting.")
    return runtime


def get_jobs() -> JobManager:
    if jobs is None:
        raise HTTPException(status_code=503, detail="Job manager is still starting.")
    return jobs


def sse(event: dict) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False, default=str) + "\n\n"


SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


# ----------------------------------------------------------------------- pages
@app.get("/")
def index():
    path = settings.static_dir / "index.html"
    if not path.exists():
        return JSONResponse({"error": "Frontend not found.", "path": str(path)}, status_code=500)
    return FileResponse(path)


@app.get("/api/health")
def health():
    return {"ok": True}


# ---------------------------------------------------------------------- status
@app.get("/api/status")
def status():
    return get_runtime().status()


@app.get("/api/skills")
def skills():
    rt = get_runtime()
    return {"skills": [skill.summary() for skill in rt.skill_loader.all()]}


@app.get("/api/skills/{name}")
def skill_detail(name: str):
    detail = get_runtime().skill_detail(name)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Skill '{name}' not found.")
    return detail


@app.get("/api/datasets")
def datasets(sample: int = Query(default=6, ge=0, le=20)):
    rt = get_runtime()
    summary = dataset_summary(settings)
    questions = load_questions(validation_path(settings))
    summary["samples"] = [
        {"id": item["id"], "question": item["question"]}
        for item in questions[:sample]
    ]
    return summary


# ------------------------------------------------------------------- documents
@app.get("/api/documents/{doc_id}")
def document(doc_id: str, start: int = 0, max_chars: int = 6000):
    chunk = get_runtime().manager.document_chunk(doc_id, start=start, max_chars=max_chars)
    if "error" in chunk:
        raise HTTPException(status_code=404, detail=chunk["error"])
    return chunk


@app.post("/api/search")
def direct_search(request: SearchRequest):
    try:
        return get_runtime().manager.search(request.query, request.method, request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------- single agent
@app.post("/api/ask")
def ask(request: AskRequest):
    rt = get_runtime()
    if not rt.manager.available_methods():
        raise HTTPException(
            status_code=503,
            detail="No retrieval index is available. Run python scripts/build_indexes.py first.",
        )
    try:
        agent = rt.make_agent()
    except LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    event_queue: queue.Queue = queue.Queue()

    def worker() -> None:
        try:
            agent.run(
                question=request.question,
                qid=request.qid,
                method=request.method,
                max_steps=request.max_steps,
                use_skills=request.use_skills,
                on_event=event_queue.put,
            )
        except Exception as exc:  # defensive: agent already catches most errors
            event_queue.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            event_queue.put({"type": "done", "answer": "", "error": str(exc)})
        finally:
            event_queue.put(None)

    thread = threading.Thread(target=worker, name="ask-stream", daemon=True)
    thread.start()

    def generate():
        while True:
            try:
                event = event_queue.get(timeout=15)
            except queue.Empty:
                yield sse({"type": "ping"})
                continue
            if event is None:
                break
            yield sse(event)
            if event.get("type") == "done":
                break

    return StreamingResponse(generate(), media_type="text/event-stream", headers=SSE_HEADERS)


# ------------------------------------------------------------------ batch jobs
@app.post("/api/runs")
def start_run(request: RunRequest):
    try:
        job = get_jobs().start(
            dataset=request.dataset,
            path=request.path,
            limit=request.limit,
            offset=request.offset,
            method=request.method,
            max_steps=request.max_steps or settings.max_steps,
            use_skills=request.use_skills,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.summary()


@app.get("/api/runs")
def list_runs():
    return {"runs": get_jobs().list()}


@app.get("/api/runs/{job_id}")
def get_run(job_id: str):
    result = get_jobs().result(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return result


@app.get("/api/runs/{job_id}/events")
def run_events(job_id: str, after: int = Query(default=0, ge=0)):
    subscription = get_jobs().subscribe(job_id)
    if subscription is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    job, backlog, subscriber = subscription

    def generate():
        try:
            for event in backlog[after:]:
                yield sse(event)
            if job.status in {"completed", "failed", "cancelled"} and any(
                event.get("type") in {"job_done", "job_error"} for event in backlog
            ):
                return
            while True:
                try:
                    event = subscriber.get(timeout=15)
                except queue.Empty:
                    yield sse({"type": "ping"})
                    continue
                yield sse(event)
                if event.get("type") in {"job_done", "job_error"}:
                    break
        finally:
            get_jobs().unsubscribe(job, subscriber)

    return StreamingResponse(generate(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/runs/{job_id}/cancel")
def cancel_run(job_id: str):
    if not get_jobs().cancel(job_id):
        raise HTTPException(status_code=400, detail="Run cannot be cancelled.")
    return {"cancelled": True}


@app.get("/api/runs/{job_id}/download")
def download_run(job_id: str):
    job = get_jobs().get(job_id)
    if not job or not job.predictions_path or not job.predictions_path.exists():
        raise HTTPException(status_code=404, detail="Predictions not found.")
    return FileResponse(
        job.predictions_path,
        media_type="application/x-ndjson",
        filename=f"{job_id}.jsonl",
    )


@app.get("/api/runs/{job_id}/run.json")
def download_run_metadata(job_id: str):
    job = get_jobs().get(job_id)
    if not job or not job.run_dir:
        raise HTTPException(status_code=404, detail="Run not found.")
    path = job.run_dir / "run.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run metadata not written yet.")
    return FileResponse(path, media_type="application/json", filename="run.json")


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})
