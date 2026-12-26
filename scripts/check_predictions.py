"""Validate a prediction file before submission.

Checks that every prediction has exactly the six required fields, that question
ids are unique, and (when a question file is supplied) that every question has
exactly one prediction.

    python scripts/check_predictions.py --predictions test_prediction.jsonl \
        --questions data/test/test_questions.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FIELDS = {"id", "question", "answer", "trajectory", "tool_calls", "total_tokens"}


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise SystemExit(f"{path}:{number}: expected a JSON object")
            records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--questions", default=None, help="question file used for the run")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        print(f"Prediction file not found: {pred_path}", file=sys.stderr)
        return 2
    records = read_jsonl(pred_path)
    problems: list[str] = []
    seen: dict[str, int] = {}

    for index, record in enumerate(records, 1):
        missing = FIELDS - set(record)
        extra = set(record) - FIELDS
        if missing:
            problems.append(f"record {index}: missing fields {sorted(missing)}")
        if extra:
            problems.append(f"record {index}: unexpected fields {sorted(extra)}")
        qid = str(record.get("id", ""))
        if not qid:
            problems.append(f"record {index}: empty id")
        seen[qid] = seen.get(qid, 0) + 1
        trajectory = record.get("trajectory")
        if not isinstance(trajectory, list):
            problems.append(f"record {index}: trajectory is not a list")
        elif not trajectory:
            problems.append(f"record {index}: trajectory is empty")
        else:
            bad_steps = [
                position
                for position, step in enumerate(trajectory, 1)
                if not isinstance(step, dict) or "kind" not in step or "step" not in step
            ]
            if bad_steps:
                problems.append(
                    f"record {index}: trajectory steps without kind/step at positions {bad_steps[:5]}"
                )
        if not isinstance(record.get("tool_calls"), int):
            problems.append(f"record {index}: tool_calls is not an integer")
        if not isinstance(record.get("total_tokens"), int):
            problems.append(f"record {index}: total_tokens is not an integer")
        if not str(record.get("answer", "")).strip():
            problems.append(f"record {index} ({qid}): empty answer")

    duplicates = {qid: count for qid, count in seen.items() if count > 1}
    if duplicates:
        problems.append(f"duplicate ids: {duplicates}")

    if args.questions:
        question_path = Path(args.questions)
        questions = read_jsonl(question_path)
        expected = [str(item.get("id")) for item in questions]
        missing_ids = [qid for qid in expected if qid not in seen]
        extra_ids = [qid for qid in seen if qid not in set(expected)]
        if missing_ids:
            problems.append(f"questions without a prediction ({len(missing_ids)}): {missing_ids[:10]}")
        if extra_ids:
            problems.append(f"predictions for unknown ids ({len(extra_ids)}): {extra_ids[:10]}")
        if len(records) != len(expected):
            problems.append(f"expected {len(expected)} records, found {len(records)}")

    if problems:
        print("FAILED")
        for problem in problems[:40]:
            print(" -", problem)
        if len(problems) > 40:
            print(f" ... and {len(problems) - 40} more")
        return 1
    print(f"OK: {len(records)} records, unique ids, six required fields, complete question coverage")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
