"""Run a matrix of configuration experiments and summarise them.

    python scripts/sweep.py --quick                       # 10-question A/B matrix
    python scripts/sweep.py --configs candidate baseline  # only these configs
    python scripts/sweep.py --full --resume               # all 100 questions, resumable

Each configuration runs ``run_test.py`` as a subprocess with its environment
overrides, is evaluated against the validation gold file, and one row per
config is appended/rewritten into ``runs/summary.csv``:

    config,n,em,avg_tool_calls,avg_tokens,note

Tuning discipline (docs/System-Performance-优化方案.md §2): sweep on the
validation set only; the test set is run once after the final configuration
is frozen.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Match run_test.py: never let a non-GBK character kill the run on Windows.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from app.dataset import validation_path  # noqa: E402
from config import Settings  # noqa: E402

# --------------------------------------------------------------------- matrix
# Every config is a set of env overrides applied on top of the current
# environment.  "candidate" is empty: it uses the frozen defaults in config.py
# (the intended submission configuration).  "baseline" turns every stage-1/2/3
# change back off to reproduce the pre-optimisation behaviour for ablations.
BASELINE_ENV = {
    "BM25_AND_FIRST": "0",
    "ANSWER_SNAPPING": "0",
    "ROUTER_MAX_SKILLS": "2",
    "SKILL_DIGEST": "0",
    "RERANK_ENABLE": "0",
    "RRF_WEIGHTS": "1.0,1.0,1.0",
    "RRF_TOP1_BONUS": "0",
    "PHRASE_FALLBACK": "0",
    "SEARCH_DUPLICATE_BLOCK": "0",
    "FORCED_QUERY_BY_METHOD": "0",
    "ADAPTIVE_STEPS": "0",
    "AUTO_SUBMIT_VERIFIED": "0",
    "STAGED_SKILLS": "0",
    "OBSERVATION_TIGHT": "0",
    "AGENT_MAX_CONTEXT_CHARS": "26000",
    "AGENT_EXTENDED_STEPS": "12",
    # Round-4 defaults flipped ON (frozen r4-final); the baseline must keep
    # reproducing the pre-optimisation behaviour, so force them back off.
    "CONVERSION_PROBE": "0",
    "SNAP_TYPO_MAP": "0",
    "SNAP_UNIT_JOIN": "0",
    "SNAP_VERBATIM_KEEP": "0",
    "SNAP_CURLY_APOS": "0",
    "SNAP_NO_SUBSTRING": "0",
}

CONFIGS: dict[str, dict[str, str]] = {
    "candidate": {},  # frozen defaults = r5-final: B3 + S bundle (typo/unit/verbatim), curly OFF
    "baseline": BASELINE_ENV,
    "no-rerank": {"RERANK_ENABLE": "0"},  # ⑤ ablation
    "no-adaptive": {"ADAPTIVE_STEPS": "0", "AUTO_SUBMIT_VERIFIED": "0"},  # ⑧ ablation
    "rrf-w": {"RRF_WEIGHTS": "1.0,1.2,0.9"},  # ⑥ sweep suggestion
    "rrf-bonus": {"RRF_WEIGHTS": "1.0,1.2,0.9", "RRF_TOP1_BONUS": "0.02"},
    "think-auto": {"LLM_THINKING": "auto"},  # ⑪
    "ctx-26k": {  # ⑩ rollback check (loose observations, old budget)
        "OBSERVATION_TIGHT": "0",
        "AGENT_MAX_CONTEXT_CHARS": "26000",
    },
    # Round 2 (2026-11-18): surface fixes + finalize snapping + behaviour
    # hardening, all in one shot.  See docs/第二轮优化-计划.md — defaults in
    # config.py stay OFF; this preset is the single candidate configuration.
    "r2-full": {
        "FINALIZE_SNAPPING": "1",
        "SNAP_TYPO_MAP": "1",
        "SNAP_UNIT_JOIN": "1",
        "FINALIZE_STRICT_FILTER": "1",
        "PROMPT_FULLNAME_HINT": "1",
        "SEARCH_PAUSE_MIN_SEARCHES": "4",
        "SEARCH_PAUSE_AUTO_OPEN": "1",
    },
    # Round 3 / B3: conversion assist only — auto find_in_document over top
    # unopened results at half budget with no candidate (docs/第三轮优化-计划.md §3).
    "r3-b3": {"CONVERSION_PROBE": "1"},
    # Round 4 (docs/第四轮优化-计划.md): r3-b3 baseline + S surface bundle
    # (typography, unit join, verbatim guard) + C candidate-chain wakeup
    # (extraction v2, finalize strict/echo filters).
    "r4": {
        "CONVERSION_PROBE": "1",
        "SNAP_TYPO_MAP": "1",
        "SNAP_UNIT_JOIN": "1",
        "SNAP_VERBATIM_KEEP": "1",
        "CANDIDATE_EXTRACT_V2": "1",
        "FINALIZE_STRICT_FILTER": "1",
        "FINALIZE_ECHO_FILTER": "1",
    },
    # Round-4 final recommendation (docs/第四轮优化-实验报告.md): r3-b3 + full
    # S surface bundle (+curly apostrophes), C track OFF — the r4 gate failed
    # (0.61) while every S fix held in both runs and replays.
    "r4-final": {
        "CONVERSION_PROBE": "1",
        "SNAP_TYPO_MAP": "1",
        "SNAP_UNIT_JOIN": "1",
        "SNAP_VERBATIM_KEEP": "1",
        "SNAP_CURLY_APOS": "1",
    },
}

QUICK = ["baseline", "candidate", "rrf-w", "rrf-bonus", "ctx-26k"]
FULL = ["candidate"]


def run_config(
    name: str,
    overrides: dict[str, str],
    input_path: Path,
    limit: int | None,
    workers: int,
    resume: bool,
    gold_path: Path,
    extra_args: str | None = None,
) -> dict:
    out_dir = ROOT / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "validation_predictions.jsonl"

    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_test.py"),
        "--input",
        str(input_path),
        "--output",
        str(out_path),
        "--workers",
        str(workers),
    ]
    if limit:
        command += ["--limit", str(limit)]
    if resume:
        command += ["--resume"]
    if extra_args:
        command += extra_args.split()

    env = dict(os.environ)
    env.update({key: str(value) for key, value in overrides.items()})

    print(f"\n=== [{name}] {overrides or '(defaults)'}")
    started = time.time()
    proc = subprocess.run(command, env=env, cwd=str(ROOT))
    duration = round(time.time() - started, 1)

    row = {
        "config": name,
        "n": 0,
        "em": "",
        "avg_tool_calls": "",
        "avg_tokens": "",
        "note": "",
    }
    if proc.returncode != 0:
        row["note"] = f"run_test exit {proc.returncode}"
        return row

    from app.evaluation import evaluate_files

    report = evaluate_files(out_path, gold_path)
    row.update(
        {
            "n": report.get("questions", 0),
            "em": report.get("em", ""),
            "avg_tool_calls": report.get("avg_tool_calls", ""),
            "avg_tokens": report.get("avg_tokens", ""),
            "note": f"{duration}s",
        }
    )
    return row


def write_summary(rows: list[dict], path: Path) -> None:
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["config", "n", "em", "avg_tool_calls", "avg_tokens", "note"])
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", choices=sorted(CONFIGS), default=None)
    parser.add_argument("--quick", action="store_true", help=f"10-question matrix: {QUICK}")
    parser.add_argument("--full", action="store_true", help="all 100 questions on the chosen configs")
    parser.add_argument("--limit", type=int, default=None, help="question subset size (default: quick=10, full=all)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="pass --resume to run_test (skip finished ids)")
    parser.add_argument("--input", default=None, help="question JSONL (default: validation set)")
    parser.add_argument("--gold", default=None, help="gold JSONL (default: validation gold)")
    parser.add_argument(
        "--extra",
        default=None,
        help="extra arguments passed verbatim to run_test.py (e.g. '--allow-mock --quiet')",
    )
    args = parser.parse_args()

    settings = Settings()
    input_path = Path(args.input) if args.input else validation_path(settings)
    gold_path = Path(args.gold) if args.gold else input_path
    if not input_path.exists():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 2

    if args.configs:
        names = args.configs
    elif args.full:
        names = FULL
    else:
        names = QUICK
        if args.limit is None:
            args.limit = 10
    if args.full and args.limit is None:
        args.limit = None

    print(f"Sweep: {names} | input={input_path} | limit={args.limit} | workers={args.workers}")
    rows = []
    for name in names:
        rows.append(
            run_config(
                name,
                CONFIGS[name],
                input_path,
                args.limit,
                args.workers,
                args.resume,
                gold_path,
                extra_args=args.extra,
            )
        )
        print(json.dumps(rows[-1], ensure_ascii=False))

    summary_path = ROOT / "runs" / "summary.csv"
    write_summary(rows, summary_path)
    print(f"\nWrote {summary_path}")
    print(f"{'config':<12} {'n':>4} {'em':>7} {'calls':>7} {'tokens':>9}  note")
    for row in rows:
        print(
            f"{row['config']:<12} {row['n']:>4} {str(row['em']):>7} "
            f"{str(row['avg_tool_calls']):>7} {str(row['avg_tokens']):>9}  {row['note']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
