"""Fast end-to-end check of the runtime, retrieval and agent loop.

    python scripts/smoke_test.py                 # retrieval + one short agent run
    python scripts/smoke_test.py --skip-agent    # retrieval only

The agent run is safe without an API key: it uses the deterministic mock LLM and
clearly labels its placeholder answer. No prediction file is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.runtime import SystemRuntime  # noqa: E402
from config import settings  # noqa: E402

DEFAULT_QUESTION = (
    "Which university was founded in the same year as the birth of the scientist "
    "who developed the technique described in the document?"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--method", default="hybrid")
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--skip-agent", action="store_true")
    args = parser.parse_args()

    runtime = SystemRuntime(settings)
    status = runtime.status()
    retrieval = status["retrieval"]
    print("LLM:      ", status["llm"].get("llm_model"), "mock" if status["llm"].get("mock") else "api")
    print("Corpus:   ", retrieval["corpus"])
    print("Methods:  ", retrieval["available"])
    print("Skills:   ", [item["name"] for item in status["skills"]])
    print("Tools:    ", [item["name"] for item in status["tools"]])

    if not retrieval["available"]:
        print("\nNo index available. Run scripts/build_indexes.py first.", file=sys.stderr)
        return 2

    query = args.question.split(" ")[:8]
    result = runtime.manager.search(" ".join(query), method=args.method, top_k=3)
    print("\nSearch:   ", json.dumps(
        {
            "method": result.get("method"),
            "methods_used": result.get("methods_used"),
            "elapsed_ms": result.get("elapsed_ms"),
            "results": [
                {"doc_id": item["doc_id"], "score": item["score"], "matched_by": item["matched_by"]}
                for item in result.get("results", [])
            ],
        },
        indent=2,
    ))
    if not result.get("results"):
        print("Search returned no documents.", file=sys.stderr)
        return 3

    if args.skip_agent:
        return 0

    agent = runtime.make_agent()
    run = agent.run(
        question=args.question,
        qid="smoke",
        method=args.method,
        max_steps=args.max_steps,
        use_skills=True,
    )
    kinds = [entry.get("kind") for entry in run.trajectory]
    print("\nAgent")
    print("  answer:    ", run.record["answer"][:140])
    print("  tool_calls:", run.record["tool_calls"])
    print("  tokens:    ", run.record["total_tokens"])
    print("  skills:    ", run.skills)
    print("  trajectory:", kinds)
    print("  error:     ", run.error)
    return 0 if run.record["tool_calls"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
