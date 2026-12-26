# Search Atlas — Intelligent Retrieval & Question Answering

Search Atlas is a collaborative Python project that answers complex questions using a retrieval-augmented, tool-calling agent. It was evaluated on the BrowseComp-Plus collection of approximately 100,000 documents.

## Highlights

- Hybrid keyword and semantic retrieval, reranking, evidence retrieval and answer verification.
- FastAPI backend and browser interface with live task traces and an evidence panel.
- Five rounds of evaluation and iteration. Full-run validation exact match improved from 54% to 63% during the project.

The results above are project-level results, not individual authorship claims. This upload preparation intentionally excludes prediction dumps, local indexes, downloaded datasets, credentials, and model weights. The original implementation and technical instructions are preserved below.

---


COMP5423 Natural Language Processing group project. The system answers multi-clue
research questions over the fixed **BrowseComp-Plus** corpus of 100,195 web
documents. It combines three retrieval categories, five tools, an iterative
tool-calling loop, structured state and context management, and four reusable
Agent Skills that are loaded at runtime and selected automatically.

Everything is served by one FastAPI application with a zero-build web interface:
a live agent trace, the current structured state, the evidence panel, a batch
evaluation runner, and a system overview.

---

## Quick start

```bash
# 1. Python environment (conda recommended; Python 3.10+)
conda activate COMP5423          # or your own environment
pip install -r requirements.txt

# 2. Data + models (about 4 GB; one-off)
python scripts/download_data.py --what all

# 3. Indexes
python scripts/build_indexes.py --sparse          # SQLite FTS5 / BM25
python scripts/build_indexes.py --instruction     # prebuilt Qwen3 vectors -> FAISS
python scripts/build_indexes.py --dense           # BGE vectors -> FAISS (GPU if available)

# 4. Credentials (optional for UI development)
cp .env.example .env
#    put DEEPSEEK_API_KEY=... in .env

# 5. Run
python run.py
#    open http://127.0.0.1:8000
```

Without an API key the server starts in **mock mode**: the complete tool loop,
state and UI work, but answers are placeholders. Mock mode is intended for UI
development only; the test set is refused in mock mode and batch test runs are
not valid predictions.

For DeepSeek's hybrid models, `LLM_THINKING=enabled` (with
`LLM_MAX_TOKENS=16384`) is recommended when producing predictions: hidden
reasoning lets the model follow the multi-clue skills and actually open
documents. Measured on validation question 1005, thinking disabled produced a
wrong answer after 21 searches and 1 opened document, while thinking enabled
reached the correct answer in 11 steps with 9 searches and 1 opened document.
The cost is time and tokens (roughly 4–6 minutes and ~120k tokens per
question). Leave `LLM_THINKING` empty with other OpenAI-compatible providers;
the switch is only sent when it is explicitly set.

## Experiments and reproduction

All performance tuning happens on the **validation set only**; the test set is
run once after the final configuration is frozen. Every optimisation is behind
an environment switch whose default is the intended submission configuration
(see `config.py`), so any ablation is a command line away.

```bash
conda activate nlp_project
cd code
python scripts/download_reranker.py        # one-off: BGE-reranker-v2-m3 (~2.3 GB)

# 10-question A/B matrix (baseline vs candidate vs RRF variants), ~25 min/config
python scripts/sweep.py --quick --workers 4

# A single configuration, resumable
python scripts/run_test.py --input data/validation/validation.jsonl \
    --output runs/candidate/validation_predictions.jsonl --limit 10 --resume --workers 4

# Score one predictions file
python scripts/evaluate.py --predictions runs/candidate/validation_predictions.jsonl \
    --gold data/validation/validation.jsonl

# Full 100-question validation of the candidate config
python scripts/sweep.py --full --resume --workers 4

# Validate a submission file before handing it in
python scripts/check_predictions.py --predictions test_prediction.jsonl \
    --questions data/test/test_questions.jsonl
```

`scripts/sweep.py` appends one CSV row per configuration to
`runs/summary.csv` (`config,n,em,avg_tool_calls,avg_tokens,note`); the report
tables are generated from those files. Named configurations: `candidate`
(frozen defaults), `baseline` (all optimisation switches off),
`no-rerank`, `rrf-w`, `rrf-bonus`, `think-auto`, `ctx-26k` — extend
`CONFIGS` in the script for more.

### Environment used

| Component | Version |
|---|---|
| Python | 3.12.15 (conda) |
| FastAPI / Uvicorn | 0.162.2 / 0.54.0 |
| PyTorch | 2.14.1+cu130 (CUDA 13 wheel; CPU also works) |
| sentence-transformers / transformers | 6.2.0 / 5.19.0 |
| FAISS | faiss-cpu 1.15.1 |
| NumPy / PyArrow | 2.5.4 / 26.0.1 |
| OpenAI client | 3.46.0 |

Install a CUDA build of torch when a compatible GPU is available; otherwise the
CPU build from `requirements.txt` works and the index build simply takes longer.


The API key is read only from `DEEPSEEK_API_KEY` / `LLM_API_KEY` (or `.env`).
No key, password or model weight is stored in the source tree.

---

## Why three retrieval categories

BrowseComp-Plus questions contain names, numbers, paraphrases and long
multi-clue descriptions. A single retriever is weak on at least one of them.

| Category | Implementation | Strength | Index |
|---|---|---|---|
| Sparse | SQLite **FTS5** with the Porter stemmer; `bm25()` ranking | exact names, rare tokens, years | `indexes/docstore.sqlite3` |
| Encoder-based dense | **BGE-base-en-v1.5** (query instruction prefix), normalized vectors, FAISS inner product | paraphrases and semantic similarity | `indexes/bge/` |
| Instruction-aware | **Qwen3-Embedding-0.6B** with the retrieval instruction; prebuilt corpus vectors | task-aware, complex questions | `indexes/qwen/` |

The three categories sit behind **one** tool, `search(query, method, top_k)`.
`method=hybrid` (the default) queries every available retriever in parallel and
fuses the result lists with **Reciprocal Rank Fusion** (`k = 60`). The agent can
choose `sparse`, `dense` or `instruction` for a particular clue, but it never
calls a retriever directly, so the graded "one unified retrieval tool"
constraint holds.

---

## Tools

| Tool | Category | Purpose |
|---|---|---|
| `search` | retrieval | the single unified search entry point; exposes all three categories |
| `open_document` | supporting | read a document chunk with global character offsets and paging |
| `find_in_document` | supporting | locate a term/phrase inside a known document and return context windows |
| `get_document_metadata` | supporting | URL, domain, length and opening text for source-quality checks |
| `submit_answer` | control | submit a concise answer plus supporting evidence and stop |

All five are described to the model, executable, and counted in
`tool_calls`. Each result is recorded as a structured observation.

---

## Agent loop and context management

The agent uses an OpenAI-compatible chat-completions tool loop (DeepSeek by
default), with a step budget and a per-step tool-call budget.

1. **Skills router** optionally selects zero or more skills from the catalog.
2. Each step rebuilds the prompt from **structured state**, not raw chat:
   sub-queries, selected evidence, visited documents, search progress, candidate
   answer, recent actions, and an optional summary of older context.
3. Tool observations are deduplicated by target (newest wins), trimmed to a
   per-observation budget, and dropped oldest-first when the total context budget
   is exceeded. Dropped observations are compacted into one-line summaries; once
   enough are dropped, an optional LLM pass folds them into the state.
4. After every result the model decides the next action. If the first response
   contains no tool call, the loop forces one retrieval so the answer is
   grounded.
5. The loop ends on `submit_answer`, on a model-only final answer, or when the
   step budget is exhausted (then a finalization prompt produces the answer).

The trajectory submitted for evaluation contains only the agent's actual
process (`start`, `skill`, `assistant`, `tool_call`, `tool_result`, `final`,
`error`); UI-only state/context snapshots are excluded.

---

## Agent Skills

Skills follow the [Agent Skills](https://agentskills.io) layout: a directory
with `SKILL.md` (YAML frontmatter `name` + `description`) and optional
`references/`. Only the catalog is in the base prompt; the selected skill's full
instructions and references are read from disk at runtime and injected for the
current question.

| Skill | When it helps |
|---|---|
| `multi-clue-decomposition` | questions with several independent constraints |
| `entity-disambiguation` | several candidates share a name or attribute |
| `search-recovery` | repeated unproductive searches; vocabulary mismatch |
| `answer-verification` | a candidate exists; check every clue before submitting |

Selection is automatic. An LLM router returns JSON (`{"skills": [...],
"reason": ...}`) over the catalog; deterministic heuristics provide a fallback
and can activate a skill mid-run (for example `search-recovery` after two
unproductive searches, `answer-verification` once a candidate exists).

---

## Web interface

- **Ask** — question input, retrieval strategy, step budget, skill toggle;
  streaming trace of skills, reasoning, tool calls and results; answer card
  with evidence; live structured state and visited documents; export trace.
- **Batch** — run validation or test question files as a background job, with
  live progress, normalised EM, tool-call and token statistics, per-question
  table, trajectory inspector and JSONL download.
- **System** — backend health, retrieval methods, tools, skills, runtime
  configuration, reproduction commands and the grading map.

Streaming uses Server-Sent Events (`text/event-stream`). The interface is
plain HTML/CSS/JS; there is no node build step.

### HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | LLM, corpus, retrievers, skills, tools, datasets |
| GET | `/api/skills`, `/api/skills/{name}` | skill catalog and full `SKILL.md` + references |
| GET | `/api/datasets` | dataset availability and sample questions |
| GET | `/api/documents/{doc_id}` | read a corpus document chunk |
| POST | `/api/search` | direct retrieval (debugging) |
| POST | `/api/ask` | run the agent, stream events over SSE |
| POST/GET | `/api/runs` | start / list batch jobs |
| GET | `/api/runs/{id}/events` | batch SSE stream |
| POST | `/api/runs/{id}/cancel` | cancel a batch after the current question |
| GET | `/api/runs/{id}/download` | download `predictions.jsonl` |

---

## Batch predictions and evaluation

The required output format is one JSON object per line with exactly:

```json
{"id": "...", "question": "...", "answer": "...", "trajectory": [...], "tool_calls": 12, "total_tokens": 34567}
```

Each trajectory entry is a chronological, machine-readable agent step with
`step`, `kind` and kind-specific fields:

| `kind` | Fields |
|---|---|
| `start` | `question`, `qid`, `max_steps` |
| `skill` | `skills` (loaded), `selected`, `name`, `reason`, `source`, `preview`, `disabled`, `tokens` (router only) |
| `assistant` | `content`, `tool_calls[]` (`id`, `name`, `arguments`), `tokens`, `finish_reason` |
| `tool_call` | `call_id`, `tool`, `arguments` (`forced` when auto-issued) |
| `tool_result` | `call_id`, `tool`, `result` (full structured tool output) |
| `final` | `answer`, `confidence`, `reason` |
| `error` | `message` |

UI-only state/context snapshots are deliberately excluded from the submitted
trajectory.

The released test questions come from
`HongruCai/COMP5423-BrowseComp-Plus-Test`. `python scripts/download_data.py
--what test` (also included in `--what all`) stores them as
`data/test/test_questions.jsonl`. When that file exists, a bare
`python scripts/run_test.py` uses it automatically; otherwise it falls back to
the validation set, so always check the printed input path. Run the test
command below with a real API key.

Web batch runs write this under `runs/<job-id>/predictions.jsonl`. The CLI
writes the same format directly:

```bash
# validation (100 questions with gold answers)
python scripts/run_validation.py --method hybrid
python scripts/evaluate.py --predictions validation_predictions.jsonl \
    --gold data/validation/validation.jsonl

# official test questions (real API key required)
# --workers is optional: 2-3 on a 16 GB laptop, 1 if memory is tight
python scripts/run_test.py --input data/test/test_questions.jsonl \
    --output test_prediction.jsonl --resume --workers 2

# validate the file before submitting: six fields, unique ids, full coverage
python scripts/check_predictions.py --predictions test_prediction.jsonl \
    --questions data/test/test_questions.jsonl
```

Evaluation uses the official normalisation: lowercase, strip punctuation,
remove articles, collapse whitespace, then exact match.

### Throughput

A real DeepSeek run spends almost all its wall-clock time waiting on the LLM;
a retrieval call takes 0.05–0.2 s. Measured on the validation set: 92 s per
question on average (three-question batch, 276 s total), 363 s for the hardest
multi-clue question seen. An initial 100-question run therefore takes roughly
2.5–3 hours sequentially, and less with `--workers`.

`--workers N` runs N questions concurrently in one process, sharing the loaded
retrievers; no extra GPU memory is needed, but every worker holds its own
structured state and document text. On a 16 GB machine use 2–3 workers (4 was
enough to trigger the operating system's memory pressure on this project's
laptop); use `--workers 1` when memory is tight. `--offset` / `--limit` /
`--resume` let a run be split or restarted, and each finished question is
flushed to the output file immediately, so an interrupted run loses at most
the questions still in flight.

Each real-model question costs roughly 50k–120k tokens depending on how many
clues and searches it needs.

The web server preloads the available retriever models and indexes in a
background thread at startup, so the first question does not pay the CUDA/model
loading cost. Disable with `AGENT_WARMUP_RETRIEVERS=0` on a memory-constrained
machine.

---

## Project layout

```
code/
  app/
    agent/        loop.py, state.py, context.py, prompts.py
    retrieval/    corpus.py (FTS5), dense.py (BGE/Qwen), unified.py (RRF)
    skills/       loader.py, selector.py
    tools/        registry.py (5 tools)
    main.py       FastAPI routes + SSE
    jobs.py       background batch runner
    runtime.py    shared runtime
    answer.py     normalisation + exact match
    dataset.py    validation/test loading
    evaluation.py EM report
  skills/         4 Agent Skills, each with SKILL.md + references/
  static/         index.html, style.css, app.js
  scripts/        download_data.py, build_indexes.py, run_test.py,
                  run_validation.py, evaluate.py, check_predictions.py
  config.py       environment-driven settings
  run.py          uvicorn entry point
```

## Submission package

`python ../package_submission.py --group Group-19` builds two archives:

```
Group-19-Code.zip
|-- test_prediction.jsonl        # generated by scripts/run_test.py with a real key
`-- code/                        # this directory, without data/indexes/models/runs/.env

Group-19-Report.zip
|-- Group-19-Report.pdf
|-- report.tex, contributions.tex, references.bib,
|   acmart.cls, ACM-Reference-Format.bst, *_table.tex
`-- figures/                     # only the figures the sources reference
```

The code archive deliberately excludes the corpus, indexes and models to keep
it small. Download them yourself:

| Resource | Location |
|---|---|
| Corpus | `https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus` |
| Test questions | `https://huggingface.co/datasets/HongruCai/COMP5423-BrowseComp-Plus-Test` |
| Validation | `https://huggingface.co/datasets/HongruCai/COMP5423-BrowseComp-Plus-Val` |
| Qwen3 vectors | `https://huggingface.co/datasets/Tevatron/browsecomp-plus-indexes` |
| Models | `https://huggingface.co/BAAI/bge-base-en-v1.5`, `https://huggingface.co/Qwen/Qwen3-Embedding-0.6B` |

`python scripts/download_data.py --what all` fetches all of them, and
`scripts/build_indexes.py` rebuilds the indexes. Do not put `data/`,
`indexes/`, `models/`, `runs/`, or `.env` into `code/`: they are large or
contain credentials and are reproducible with the commands above.
The API key is supplied only through the environment (or a local, git-ignored
`.env`).

---

## Design notes and limitations

- The corpus text is fixed; the agent is expected to be grounded only in it.
  Retrieved snippets are not treated as facts on their own when a decisive clue
  needs the full document.
- Sparse retrieval uses the Porter stemmer, so it can miss some inflections;
  dense and instruction-aware retrieval cover paraphrases, and RRF reduces
  dependence on any single ranking.
- The Qwen3 document vectors are the prebuilt Tevatron vectors; BGE vectors are
  computed locally. Both are normalised so FAISS inner product equals cosine
  similarity.
- Evaluation is normalised exact match, so wording differences that are
  semantically correct can still score 0. The answer prompt therefore asks for
  the bare value only.
- The test questions are not available until roughly two weeks before the
  deadline. Until then, the validation set is the runnable benchmark; the same
  agent and tool stack are used for both.
- Mock mode exists so the interface can be demonstrated without spending API
  credits. It is never accepted for the official test predictions.
