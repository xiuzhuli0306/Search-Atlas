"""Normalised EM evaluation and prediction-file helpers."""
from __future__ import annotations

import json
from pathlib import Path

from app.answer import exact_match, normalize_for_em


def load_predictions(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def evaluate(predictions: list[dict], gold: list[dict]) -> dict:
    gold_by_id = {str(item.get("id")): str(item.get("answer", "")) for item in gold}
    details = []
    correct = 0
    total = 0
    tool_calls = 0
    tokens = 0
    for row in predictions:
        qid = str(row.get("id", ""))
        if qid not in gold_by_id:
            continue
        prediction = str(row.get("answer", ""))
        reference = gold_by_id[qid]
        is_correct = exact_match(prediction, reference)
        total += 1
        correct += int(is_correct)
        tool_calls += int(row.get("tool_calls", 0) or 0)
        tokens += int(row.get("total_tokens", 0) or 0)
        details.append(
            {
                "id": qid,
                "prediction": prediction,
                "reference": reference,
                "em": is_correct,
                "normalized_prediction": normalize_for_em(prediction),
                "normalized_reference": normalize_for_em(reference),
            }
        )
    return {
        "questions": total,
        "correct": correct,
        "em": round(correct / total, 4) if total else 0.0,
        "tool_calls": tool_calls,
        "total_tokens": tokens,
        "avg_tool_calls": round(tool_calls / total, 2) if total else 0.0,
        "avg_tokens": round(tokens / total, 1) if total else 0.0,
        "details": details,
    }


def evaluate_files(predictions_path: Path, gold_path: Path) -> dict:
    predictions = load_predictions(predictions_path)
    gold = load_predictions(gold_path)
    return evaluate(predictions, gold)
