"""Validation and test question loading."""
from __future__ import annotations

import json
from pathlib import Path

from config import Settings


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
    return rows


def _read_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("questions") or data.get("data") or []
    return [item for item in data if isinstance(item, dict)]


def load_questions(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = _read_jsonl(path) if path.suffix.lower() in {".jsonl", ".jsonlines"} else _read_json(path)
    normalized: list[dict] = []
    for index, row in enumerate(rows):
        question = str(row.get("question") or row.get("query") or "").strip()
        if not question:
            continue
        qid = row.get("id", row.get("query_id", row.get("qid", index)))
        normalized.append(
            {
                "id": str(qid),
                "question": question,
                "answer": str(row.get("answer", "") or ""),
            }
        )
    return normalized


def validation_path(settings: Settings) -> Path:
    return settings.validation_dir / "validation.jsonl"


def test_question_candidates(settings: Settings) -> list[Path]:
    return [
        settings.data_dir / "test" / "test_questions.jsonl",
        settings.data_dir / "test" / "test.jsonl",
        settings.data_dir / "test_questions.jsonl",
        settings.data_dir / "validation" / "test_questions.jsonl",
    ]


def find_test_questions(settings: Settings) -> Path | None:
    for path in test_question_candidates(settings):
        if path.exists():
            return path
    return None


def dataset_summary(settings: Settings) -> dict:
    val = load_questions(validation_path(settings))
    test_path = find_test_questions(settings)
    test = load_questions(test_path) if test_path else []
    return {
        "validation": {
            "path": str(validation_path(settings)),
            "exists": validation_path(settings).exists(),
            "count": len(val),
        },
        "test": {
            "path": str(test_path) if test_path else "",
            "exists": bool(test_path),
            "count": len(test),
        },
    }


def load_dataset(settings: Settings, dataset: str, path: str | None = None) -> tuple[list[dict], str]:
    if dataset == "validation":
        target = validation_path(settings)
        return load_questions(target), str(target)
    if dataset == "test":
        target = Path(path) if path else find_test_questions(settings)
        if target is None:
            return [], ""
        return load_questions(target), str(target)
    if path:
        target = Path(path)
        return load_questions(target), str(target)
    return [], ""
