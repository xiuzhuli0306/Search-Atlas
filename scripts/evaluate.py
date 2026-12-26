"""Evaluate a predictions JSONL against a gold JSONL.

    python scripts/evaluate.py --predictions validation_predictions.jsonl \
        --gold data/validation/validation.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Same GBK guard as run_test.py: mismatch details embed raw answers.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from app.evaluation import evaluate_files, load_predictions  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--errors", type=int, default=10, help="show N mismatches")
    args = parser.parse_args()

    report = evaluate_files(Path(args.predictions), Path(args.gold))
    details = report.pop("details")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.errors:
        print("\nMismatches:")
        shown = 0
        for item in details:
            if item["em"]:
                continue
            print(f"- id={item['id']}")
            print(f"    pred: {item['prediction'][:160]!r}")
            print(f"    gold: {item['reference'][:160]!r}")
            shown += 1
            if shown >= args.errors:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
