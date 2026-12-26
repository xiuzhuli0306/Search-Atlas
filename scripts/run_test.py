"""Run the agent over a question file and write test_prediction.jsonl.

    python scripts/run_test.py --input data/validation/validation.jsonl --output validation_predictions.jsonl
    python scripts/run_test.py --input data/test/test_questions.jsonl --output test_prediction.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Progress lines embed raw answers; on a piped Windows console the default
# GBK codec cannot encode some corpus characters (ñ, …) and one such print
# killed a whole batch mid-run (2026-11-18).  Force UTF-8 with replacement
# so reporting can never take the batch down.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from app.answer import exact_match  # noqa: E402
from app.dataset import find_test_questions, load_questions, validation_path  # noqa: E402
from app.evaluation import evaluate  # noqa: E402
from app.runtime import SystemRuntime  # noqa: E402
from config import settings  # noqa: E402

# Payment/auth failures are fatal for the whole batch: continuing would write
# "unknown" placeholder records that poison the prediction file (observed
# when the API balance ran dry mid-sweep on 2026-11-17).
_FATAL_ERROR_RE = re.compile(
    r"error code:\s*40[12]|insufficient\s+balance|invalid\s+api\s+key"
    r"|authentication|unauthorized|permission\s+denied|exceeded\s+your\s+current\s+quota",
    re.IGNORECASE,
)


class FatalRunError(RuntimeError):
    """A batch-wide failure (no balance, bad key) — abort instead of writing junk."""


def read_done_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                ids.add(str(json.loads(line).get("id")))
            except Exception:
                continue
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="question JSONL (default: validation, else test file)")
    parser.add_argument("--output", default="test_prediction.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--method", default="hybrid")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--no-skills", action="store_true")
    parser.add_argument("--resume", action="store_true", help="append and skip ids already in --output")
    parser.add_argument("--allow-mock", action="store_true", help="allow placeholder mock predictions")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Run questions concurrently in one process (default 1). The agents spend "
            "most of their time waiting on the LLM API while retrieval is a few "
            "milliseconds, so 4-6 workers usually cut wall-clock time by 4-6x without "
            "extra GPU memory."
        ),
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.input:
        input_path = Path(args.input)
    else:
        # Prefer the released test file when it is present, so that a bare
        # invocation for the final submission never silently scores validation.
        test_path = find_test_questions(settings)
        input_path = test_path if test_path and test_path.exists() else validation_path(settings)
    if not input_path or not input_path.exists():
        print(f"Question file not found: {input_path}", file=sys.stderr)
        return 2
    questions = load_questions(input_path)
    if not questions:
        print(f"No questions in {input_path}", file=sys.stderr)
        return 2
    questions = questions[args.offset :]
    if args.limit:
        questions = questions[: args.limit]

    runtime = SystemRuntime(settings)
    if runtime.llm is None:
        print(f"LLM unavailable: {runtime.llm_error}", file=sys.stderr)
        return 2
    if getattr(runtime.llm, "is_mock", False) and not args.allow_mock:
        print(
            "Refusing to write predictions with the mock LLM.\n"
            "Set DEEPSEEK_API_KEY (or LLM_API_KEY), or pass --allow-mock for a UI test.",
            file=sys.stderr,
        )
        return 2
    if not runtime.manager.available_methods():
        print("No retrieval index. Run: python scripts/build_indexes.py", file=sys.stderr)
        return 2

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = read_done_ids(output_path) if args.resume else set()
    mode = "a" if args.resume else "w"
    predictions: list[dict] = []
    if args.resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    predictions.append(json.loads(line))
                except Exception:
                    continue

    pending = [item for item in questions if str(item["id"]) not in done_ids]
    position = {str(item["id"]): index for index, item in enumerate(questions, start=1)}

    def solve(item: dict) -> tuple[dict, str | None, float]:
        qid = str(item["id"])
        began = time.time()
        agent = runtime.make_agent()
        try:
            result = agent.run(
                question=item["question"],
                qid=qid,
                method=args.method,
                max_steps=args.max_steps,
                use_skills=not args.no_skills,
            )
            record = result.record
            error = result.error
        except Exception as exc:  # one bad question must not abort the batch
            error = f"{type(exc).__name__}: {exc}"
            record = {
                "id": qid,
                "question": item["question"],
                "answer": "unknown",
                "trajectory": [{"step": 0, "kind": "error", "message": error}],
                "tool_calls": 0,
                "total_tokens": 0,
            }
        if error and _FATAL_ERROR_RE.search(error):
            raise FatalRunError(
                f"question {qid}: {error[:220]} — aborting the batch so no "
                "placeholder records are written. Fix the API account and rerun."
            )
        return record, error, time.time() - began

    def report(item: dict, record: dict, error: str | None, duration: float) -> None:
        gold = item.get("answer", "")
        marker = ""
        if gold:
            marker = "EM=1" if exact_match(record["answer"], gold) else "EM=0"
        if not args.quiet:
            print(
                f"[{position[str(item['id'])]}/{len(questions)}] id={record['id']} {marker} "
                f"calls={record['tool_calls']} tokens={record['total_tokens']} "
                f"{duration:.0f}s answer={record['answer'][:90]!r}"
                + (f" error={error}" if error else ""),
                flush=True,
            )

    started = time.time()
    workers = max(1, int(args.workers or 1))
    with open(output_path, mode, encoding="utf-8") as out:
        fatal: FatalRunError | None = None
        if workers == 1:
            for item in pending:
                try:
                    record, error, duration = solve(item)
                except FatalRunError as exc:
                    fatal = exc
                    break
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                predictions.append(record)
                report(item, record, error, duration)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(solve, item): item for item in pending}
                for future in as_completed(futures):
                    item = futures[future]
                    try:
                        record, error, duration = future.result()
                    except FatalRunError as exc:
                        # Stop writing; drain in-flight questions, cancel the rest.
                        if fatal is None:
                            fatal = exc
                            for pending_future in futures:
                                pending_future.cancel()
                        continue
                    if fatal is not None:
                        continue
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    predictions.append(record)
                    report(item, record, error, duration)
        if fatal is not None:
            print(f"\nFATAL, batch aborted: {fatal}", file=sys.stderr)
            return 2

    elapsed = round(time.time() - started, 1)
    print(f"\nWrote {len(predictions)} predictions to {output_path} in {elapsed}s")
    if any(item.get("answer") for item in questions):
        report = evaluate(predictions, questions)
        print(
            f"EM={report['em']:.4f} ({report['correct']}/{report['questions']}) "
            f"avg_calls={report['avg_tool_calls']} avg_tokens={report['avg_tokens']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
