# System Implementation

This document describes the design of the submitted system. It maps each
graded requirement to the code that implements it.

---

## 1. Overview

The system answers BrowseComp-Plus questions over a fixed corpus of 100,195 web
documents. A single FastAPI process hosts the agent, the retrieval stack and the
web interface. There are two entry points to the same agent:

* **Interactive** — `POST /api/ask` streams the complete agent process to the
  browser over Server-Sent Events.
* **Batch** — `POST /api/runs` or `scripts/run_test.py` runs a question file
  sequentially and writes `predictions.jsonl` in the required format.

```
                   ┌──────────────────────────── web UI (static/) ───────────────────────────┐
                   │  Ask: question + settings      Batch: progress / EM / table / trajectory │
                   └───────────────────────────────┬──────────────────────────────────────────┘
                                                   │ JSON + SSE
┌──────────────────────────────────────────────────▼─────────────────────────────────────────┐
│ FastAPI (app/main.py)                                                                       │
│   /api/ask → SearchAgent.run(on_event)          /api/runs → JobManager (background thread)  │
└──────────────────────────────────────────────────┬─────────────────────────────────────────┘
                                                   │
                 ┌─────────────────────────────────▼──────────────────────────────────┐
                 │ SearchAgent (app/agent/loop.py)                                    │
                 │                                                                    │
                 │  SkillSelector ──► SkillLoader ──► skills/*/SKILL.md + references  │
                 │        │                                                           │
                 │        ▼                                                           │
                 │  ContextManager ──► system prompt + state + skills + observations   │
                 │        │                                                           │
                 │        ▼                                                           │
                 │  LLM (OpenAI-compatible) ──► tool calls ──► ToolRegistry            │
                 │        ▲                                      │                    │
                 │        └──────────── AgentState ◄─────────────┘                    │
                 └─────────────────────────────────┬──────────────────────────────────┘
                                                   │
                 ┌─────────────────────────────────▼──────────────────────────────────┐
                 │ RetrieverManager.search(query, method)                             │
                 │   sparse: SQLite FTS5/BM25   dense: BGE+FAISS   instruction: Qwen3 │
                 │                     └──────── RRF fusion ────────┘                  │
                 └────────────────────────────────────────────────────────────────────┘
```

---

## 2. Retrieval (8%)

### 2.1 Sparse — SQLite FTS5 with Okapi BM25

The corpus is stored once in `indexes/docstore.sqlite3`:

* `docs(rowid, docid, text, url)` — the content table.
* `docs_fts` — an FTS5 **external-content** table (no duplicate text), tokenised
  with `porter unicode61`.

The index is populated with `INSERT INTO docs_fts(docs_fts) VALUES('rebuild')`,
which is the required way to build an external-content FTS table. Queries are
built from de-duplicated content terms (stopwords removed, 16-term cap) joined
with `OR`, and ranked with FTS5's built-in `bm25()`:

```sql
SELECT d.docid, d.url, bm25(docs_fts) AS rank,
       snippet(docs_fts, 0, '<<', '>>', ' … ', 30) AS snip
FROM docs_fts JOIN docs d ON d.rowid = docs_fts.rowid
WHERE docs_fts MATCH ? ORDER BY rank LIMIT ?
```

BM25 returns a negative score (better = more negative); the manager stores
`-rank` so all retrievers share "higher is better".

### 2.2 Encoder-based dense — BGE-base-en-v1.5

* Model: `BAAI/bge-base-en-v1.5`, 768-dimensional CLS embedding.
* Documents are encoded with `normalize_embeddings=True` (cosine similarity);
  queries use BGE's retrieval instruction:
  `Represent this sentence for searching relevant passages: `.
* Index: `faiss.IndexFlatIP(768)` (exact inner product = cosine on unit
  vectors), stored at `indexes/bge/index.faiss` with `docids.json` and
  `meta.json`.
* Documents are truncated to 3,000 characters before encoding and tokenised to
  256 tokens; this keeps the index build tractable while covering the lead of
  each page (the corpus documents are short web pages).

### 2.3 Instruction-aware — Qwen3-Embedding-0.6B

* Model: `Qwen/Qwen3-Embedding-0.6B`, 1024-dimensional.
* Query instruction:
  `Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: `
  (applied through `prompt_name="query"` when supported, otherwise as a literal
  prefix).
* Corpus vectors are the prebuilt Tevatron
  `browsecomp-plus-indexes` shards, loaded through a numpy-only restricted
  unpickler, L2-normalised, de-duplicated by docid, and stored in
  `faiss.IndexFlatIP(1024)`.

Using the prebuilt document vectors avoids re-encoding 100k documents with a
0.6B model while still performing our own query encoding and FAISS search.

### 2.4 One unified tool and RRF

The agent sees exactly one retrieval tool:

```
search(query: str, method: "hybrid"|"sparse"|"dense"|"instruction", top_k: int)
```

`method=hybrid` runs every available retriever **in parallel** over a candidate
pool of `max(40, 5·top_k)` results each, then fuses:

```
RRF(d) = Σ_r 1 / (60 + rank_r(d))
```

For each fused document the tool returns `doc_id`, `score`, `url`, a query
-centred snippet with `<<highlight>>` markers, `matched_by` and per-retriever
`source_ranks`. If a requested method is unavailable the manager falls back to
the available set and attaches an explanatory `note` to the result.

The sparse index also serves document reads (`open_document`,
`find_in_document`, `get_document_metadata`) and the document reader modal, so
all components see exactly the same fixed corpus.

---

## 3. Tools (4%)

`app/tools/registry.py` defines five tools. Each has a JSON schema, a handler,
and every execution is counted and turned into an observation.

| Tool | Arguments | Behaviour |
|---|---|---|
| `search` | `query`, `method`, `top_k` | unified retrieval as above; records the query, method and result ids in state |
| `open_document` | `doc_id`, `start`, `max_chars` (200–8000) | returns a chunk with `start`, `end`, `total_chars`, `has_more`, `next_start`; records evidence |
| `find_in_document` | `doc_id`, `query`, `max_hits` | case-insensitive term search inside a known document; returns offsets, term counts and context windows |
| `get_document_metadata` | `doc_id` | URL, domain, character/word count and opening text for source-quality judgement |
| `submit_answer` | `answer`, `confidence`, `evidence[]` | cleans the answer, checks it is grounded, records submitted evidence, marks the state finished and stops the loop |

Two grounding guards sit on `submit_answer`, because the observed failure mode
of the real model was to guess a plausible name from memory after opening an
unrelated page:

1. submission is rejected until at least one document has been opened;
2. the answer's tokens must occur in an opened document's text or in the quotes
   passed as `evidence`, and a submitted quote only counts when its text is
   actually present in the cited document (model-written quotations are not
   trusted on their own). When the answer is not grounded, the tool points at
   the seen-but-unopened document whose text contains it and asks the agent to
   open it. One further attempt is always accepted, so a legitimate paraphrase
   can never deadlock a run.

Two loop-level rules complete the picture. `search` pauses after six searches
with no document opened and returns a tool error listing doc_ids, so a run
cannot search indefinitely while reading nothing. If the agent answers the
pause with another search, the top document in that list is opened
automatically and its text is returned in place of the search result, so the
guard nudges the agent into reading instead of deadlocking it. And a reply that
refuses ("I cannot determine…") is never accepted as a prediction: while
budget remains it is rejected with an instruction observation and the agent
continues; at the budget boundary the finalisation pass forces a best-effort
answer. If both finalisation attempts still refuse and no candidate exists,
the record carries the explicit answer `unknown` so every prediction keeps a
non-empty answer field.

The end-of-budget finalisation call runs with reasoning explicitly disabled:
the answer is already implied by the state, and with reasoning enabled the
whole small completion budget was consumed by hidden tokens, which made an
earlier run return an empty answer.

Tool errors never crash the agent: the registry converts unknown tools, bad
arguments and handler exceptions into `{"error": ...}` observations, which the
model can recover from.

---

## 4. Iterative agent (14%)

### 4.1 Loop

`SearchAgent.run` (app/agent/loop.py) implements a ReAct-style tool loop:

```
state = AgentState(question)
skills = SkillSelector.select_initial(question)          # once
load selected SKILL.md bundles

for step in 1..max_steps:
    messages = ContextManager.build(system, skills, state, observations)
    response = LLM.chat(messages, tools=registry.schemas())
    record token usage
    if response has no tool calls:
        if no search has happened: force one search; continue
        else: treat the text as the final answer; stop
    for call in response.tool_calls[:3]:
        state.tool_calls += 1
        result = registry.execute(call.name, call.arguments)
        observations.append(result)
        if call is submit_answer and accepted: stop
    activate state-dependent skills if needed

if not finished:
    finalization prompt over the structured state → answer
```

The next action always depends on the previous tool result: observations are
appended to the prompt, and the model can switch retrieval method, open a
document it just found, verify a term inside it, or submit.

The run's `method` (chosen in the UI or with `--method`) is stored in
`AgentState.default_method` and rendered into both the structured state and the
continuation prompt. The `search` tool uses it when `method` is omitted and the
forced grounding search uses it explicitly, so the UI's retrieval-strategy
control has a real effect; the model may still override the method for a
particular clue.

### 4.2 Structured state

`AgentState` (app/agent/state.py) is the authoritative record, independent of
the chat history:

* question, sub-queries (deduplicated, capped at 10)
* visited documents (`doc_id`, URL, domain, snippet, opened, open count, notes)
* selected evidence (`doc_id`, quote, note, step, origin: opened/find/submit)
* search history (`query`, method, result ids, elapsed ms; last 30)
* recent action log (last 24)
* context summary, candidate answer, final answer, confidence
* loaded skills and the reason each was selected
* step, tool calls, token counters, timestamps

The state is serialised to the UI after every tool, and rendered as text for the
model at every step.

### 4.3 Context management

`ContextManager.build` (app/agent/context.py) constructs each prompt from five
parts, in this order:

1. the system prompt with the current skill catalog;
2. one system message per loaded skill (instructions + references, budgeted);
3. a rendered structured state (question, evidence, visited docs, searches,
   earlier-context summary, candidate, recent actions);
4. deduplicated tool observations, newest first, fitted to the remaining
   character budget;
5. a continuation instruction with step number, remaining budget and the last
   thought.

Management policies:

* **Deduplication** — identical tool targets collapse to the newest observation
  (`search:query:method`, `open:doc_id`, `find:doc_id:query`, ...).
* **Per-observation truncation** — long documents/hits are cut to
  `AGENT_OBSERVATION_CHARS` (default 2,400) with an explicit truncation marker.
* **Budget fitting** — observations are added newest-first while they fit; ones
  that do not fit are replaced by a one-line compact form if possible, otherwise
  dropped.
* **Compression** — when at least four observations were dropped and no summary
  exists yet, `summarize_dropped` makes one LLM call to fold them into a
  `context_summary` stored in the state (disabled in mock mode).
* **State trimming** — `state.summary(max_chars)` keeps the head (question and
  evidence) and the tail (recent progress) when over budget.

The total character budget (`AGENT_MAX_CONTEXT_CHARS`, default 26,000, roughly
6.5k tokens) is enforced before the request is sent.

### 4.4 Robustness

* The LLM client retries transient failures (3 attempts, exponential backoff)
  and repairs truncated JSON arguments.
* A first response with no tool call triggers one forced retrieval, preventing
  ungrounded answers.
* All exceptions inside the loop become an `error` event plus a best-effort
  answer; batch jobs keep going after a per-question failure.
* Mock mode implements a scripted search → open → find → submit trajectory so
  the interface, state and evaluation plumbing can be demonstrated without an
  API key. Mock predictions are explicitly refused for the test set.

---

## 5. Agent Skills (10%)

### 5.1 Layout and loading

```
skills/<name>/
  SKILL.md            YAML frontmatter: name, description; then the procedure
  references/*.md     deeper material, loaded only with the skill
```

`SkillLoader` discovers directories at startup and parses the frontmatter. The
catalog (name + description only) is injected into the system prompt. When a
skill is selected, `load_bundle` reads its `SKILL.md` and references from disk,
trims the bundle to `AGENT_SKILL_CHARS` (7,000) and prepends it as a runtime
system message. Nothing beyond the catalog is read for unselected skills.

### 5.2 The four skills

| Name | Procedure |
|---|---|
| `multi-clue-decomposition` | extract every constraint, order by selectivity, map each to a search query, maintain a clue table, search one clue at a time |
| `entity-disambiguation` | build a candidate × attribute matrix, prefer distinguishing attributes, verify identity from a document rather than a snippet |
| `search-recovery` | diagnose empty/irrelevant results; switch method, drop generic words, try exact names/numbers, use a document's own vocabulary |
| `answer-verification` | check each clue independently, require a supporting quote, reject candidates with unexplained constraints, submit only the bare value |

Each directory contains focused reference material (clue patterns, candidate
matrix template, query reformulation patterns, verification rubric).

### 5.3 Automatic selection

`SkillSelector.select_initial` sends the question and the catalog to the LLM and
asks for strict JSON:

```json
{"skills": ["multi-clue-decomposition"], "reason": "..."}
```

Names are validated against the loader; unknown names and malformed JSON are
discarded. If the model is unavailable or returns nothing usable, a
deterministic heuristic selects based on question structure (number of
constraints, whether multiple candidates are plausible, phrasing). Mid-run,
`select_for_state` activates `search-recovery` after two searches that produced
no opened documents, and `answer-verification` once a candidate answer exists
and is not yet loaded. Every selection carries a reason, shown in the UI.

---

## 6. Web interface (4%)

`static/index.html`, `static/style.css`, `static/app.js` — no framework and no
build step.

* **Ask view** — question composer with sample questions; retrieval strategy,
  max steps and skills toggle; skill catalog; streaming trace where each skill
  selection, reasoning block, tool call, arguments, result and final answer is a
  timeline card; right rail with live structured state (progress, sub-queries,
  searches, visited documents, candidate) and the evidence list; answer card
  with confidence, calls, tokens, duration and supporting quotes; document
  reader modal; copy answer and export trace as JSON.
* **Batch view** — dataset, limit, offset, method and skills; live progress bar
  and EM / tool-call / token metrics; per-question table with EM badges and
  skill tags; click a row to inspect its full trajectory; download the JSONL;
  cancel the job.
* **System view** — health, the three retrieval methods and their backends,
  all tools, all skills, runtime configuration, reproduction commands and the
  grading map.

The trace and state are the same objects used for evaluation, so what the
examiner sees is what the agent actually did.

---

## 7. Evaluation harness

* `app/evaluation.py` implements the official normalisation (lowercase, strip
  punctuation, remove articles `a/an/the`, collapse whitespace) and exact
  match. Reports correct count, EM, total/avg tool calls and tokens.
* `JobManager` runs questions sequentially in a background thread, writes each
  record to `runs/<id>/predictions.jsonl` immediately (crash-safe), publishes
  SSE events (`job_start`, `question_start`, `question_done`, `progress`,
  `job_done`/`job_error`) and writes a trajectory-free `run.json` summary.
* Each prediction contains exactly the six required fields:
  `id`, `question`, `answer`, `trajectory`, `tool_calls`, `total_tokens`.
* EM is computed only over questions that actually have a gold answer; test
  runs therefore report no EM rather than a misleading zero.
* `scripts/run_test.py` supports `--resume` (skip ids already present),
  `--limit/--offset`, method/step/skill options, and refuses to write
  predictions with the mock LLM unless `--allow-mock` is explicitly passed.

---

## 8. Configuration and secrets

`config.py` resolves all paths relative to `code/` and reads every secret from
the environment (optionally `.env`, which is git-ignored). `.env.example`
documents the variables. Nothing sensitive is logged or sent to the browser:
`Settings.public_status()` exposes only model name, base URL, whether a key is
present, and budgets.

---

## 9. Mapping to the grading scheme

| Requirement | Implementation |
|---|---|
| Three retrieval categories (8%) | `retrieval/corpus.py` (BM25), `retrieval/dense.py` (BGE, Qwen3), indexes built by `scripts/build_indexes.py` |
| Exactly one retrieval tool | only `search` has category `retrieval`; method is a parameter; `unified.py` owns all retrievers |
| Supporting tools (4%) | `open_document`, `find_in_document`, `get_document_metadata`, `submit_answer` in `tools/registry.py` |
| Basic iterative agent (14%) | `agent/loop.py` tool loop with step and call budgets |
| Results affect subsequent actions | observations re-enter the prompt each step; forced search; method switching; mid-run skill activation |
| Structured state | `agent/state.py`, serialised to UI and rendered to the model |
| Context management | `agent/context.py`: dedup, truncation, budget fitting, compaction, optional summarisation |
| Reusable skills (10%) | `skills/*/SKILL.md` + `references/`, `skills/loader.py` |
| Automatic skill selection | `skills/selector.py` LLM router + heuristics + state-dependent activation |
| Web UI (4%) | `static/` Ask / Batch / System views with trace, state and evidence |
| Prediction format | `jobs.py`, `scripts/run_test.py`: six-field JSONL, one record per question |

---

## 10. Reproduction

```bash
pip install -r requirements.txt
python scripts/download_data.py --what all
python scripts/build_indexes.py --sparse
python scripts/build_indexes.py --instruction
python scripts/build_indexes.py --dense
python run.py                       # interactive UI
python scripts/run_validation.py --method hybrid
```

The BGE index build uses CUDA when available and falls back to CPU. The Qwen
index is built from the downloaded vector shards and needs no model forward
pass.

---

## 11. Verification performed

| Check | Result |
|---|---|
| Corpus + sparse index | 100,195 documents; SQLite FTS5 database 4.41 GB |
| Sparse query (`Arwa University`) | returns documents 86190, 5412, 82002; 0.6 s |
| Qwen index | 100,195 × 1024, 410 MB; query latency 0.2 s after model load |
| BGE dense index | 100,195 × 768, 308 MB; built in 1,248 s on the RTX 4070; query latency 0.05 s after model load |
| Three-way retrieval | `available_methods()` returns `sparse`, `dense`, `instruction`; `hybrid` fuses all three |
| Targeted retrieval | an entity query (e.g. `"American Cancer Society"`) returns the matching document from all three retrievers; dense 65 ms and instruction 170 ms after model load |
| Validation set `data/validation/validation.jsonl` | 100 questions loaded |
| Web server | `python run.py` starts, `/api/status` reports corpus and retrievers |
| Startup warmup | background preload: sparse 0.7 s, dense 23.9 s (model load), instruction 4.5 s; `/api/status.runtime.warmup_done` becomes true |
| `POST /api/ask` (mock) | full SSE stream: `start`, `skill`, `assistant`, `tool_call`, `tool_result`, `state`, `context`, `final`, `done` |
| UI browser run (headless Edge + CDP) | question submitted with `method=sparse`; 9 trace cards and 3 evidence items rendered; answer card and state updated; **no JavaScript exceptions** |
| Batch run (1 validation question) | `question_start → question_done → progress → job_done`; six-field prediction written |
| `scripts/check_predictions.py` | OK: unique id, six required fields, complete coverage |
| Mobile layout (420 px viewport) | `scrollWidth == innerWidth`, no horizontal overflow |
| Real LLM, thinking disabled (validation 1005) | 24 tool calls, 21 searches, 1 opened document, 87,403 tokens, 56 s → **wrong** answer recalled from memory |
| Real LLM, thinking enabled (validation 1005) | 23 tool calls, 9 searches, 1 opened document (correct doc at step 3, then verified with `find_in_document`), 119,081 tokens, 363 s → **correct** answer `Folke Karl Skoog` |
| Real LLM, 3-question batch (1007, 1019, 102) | 3/3 exact, 276 s total (92 s per question), 18.3 tool calls and 75.6k tokens on average |
| Real LLM, 2 workers (1026, 1035) | concurrency validated in one process: 189 s wall-clock for a 294 s sequential workload; 1035 correct, 1026 wrong (memory guess after opening an unrelated page), which motivated the grounding guard |
| Real LLM, 3 workers (1066, 1089, 1091) | search pause, refusal rejection and grounded submission exercised end to end: 1091 replaced its earlier refusal with a best guess; every record now carries a non-empty answer |
| Answer format (1092) | model wrote `12 August 1985` where the gold is `12/08/1985`; the prompt now requires copying dates and numbers as the source writes them |

Two observations from the real-model runs. First, hidden reasoning matters for
tool discipline: without it the agent keeps re-querying and guesses; with it the
agent decomposes the clues, opens the decisive document and only then submits.
Second, the run is slow (~6 min) and token-hungry (~120k), so predictions are
produced in resumable chunks (`--offset` / `--limit` / `--resume`).

The UI and batch checks in the table above were also exercised in mock mode
while the key was absent. Mock predictions are marked and are never accepted
for the test set; the same path with `DEEPSEEK_API_KEY` set produces real
answers and token accounting.
