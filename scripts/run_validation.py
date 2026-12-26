"""Convenience wrapper: run the 100-question validation set."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.dataset import validation_path  # noqa: E402
from config import settings  # noqa: E402


def main() -> int:
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_test.py"),
        "--input",
        str(validation_path(settings)),
        "--output",
        str(ROOT / "validation_predictions.jsonl"),
        *sys.argv[1:],
    ]
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
