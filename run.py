"""Entry point: start the web interface.

    python run.py
    python run.py --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import argparse

import uvicorn

from config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the search-agent web UI")
    parser.add_argument("--host", default=settings.host)
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    print("=" * 72)
    print("  COMP5423 Skill-Augmented Search Agent")
    print(f"  UI:  http://{args.host}:{args.port}")
    if settings.mock_llm:
        print("  LLM: MOCK MODE (no DEEPSEEK_API_KEY found)")
        print("       Answers are placeholders; set the key for real runs.")
    else:
        print(f"  LLM: {settings.llm_model} via {settings.llm_base_url}")
    print("=" * 72)
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
