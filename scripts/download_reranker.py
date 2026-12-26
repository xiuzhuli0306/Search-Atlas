"""Download the cross-encoder reranker model into code/models/.

    python scripts/download_reranker.py                     # BGE-reranker-v2-m3
    python scripts/download_reranker.py --model BAAI/other  # any CrossEncoder model

The default target matches ``RERANK_MODEL`` in config.py.  Only needed on the
machine that runs the agent; the reranker degrades to plain RRF without it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402

DEFAULT_REPO = "BAAI/bge-reranker-v2-m3"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_REPO, help="HuggingFace repo id")
    args = parser.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except Exception:
        print("huggingface_hub is required: pip install -r requirements.txt", file=sys.stderr)
        return 2

    target = settings.models_dir / args.model.split("/")[-1]
    print(f"Downloading {args.model} -> {target}")
    snapshot_download(
        repo_id=args.model,
        local_dir=target,
        allow_patterns=["*.json", "*.txt", "*.safetensors", "tokenizer*", "vocab*", "special_tokens_map*"],
    )
    print("Done. Reranker is active when RERANK_ENABLE=1 (default).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
