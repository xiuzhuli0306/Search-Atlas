"""Download the BrowseComp-Plus data, indexes and embedding models.

Usage (run with the COMP5423 conda environment):
    python scripts/download_data.py --what all
    python scripts/download_data.py --what corpus qwen models
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEXES = ROOT / "indexes"
MODELS = ROOT / "models"

VAL_REPO = "HongruCai/COMP5423-BrowseComp-Plus-Val"
TEST_REPO = "HongruCai/COMP5423-BrowseComp-Plus-Test"
CORPUS_REPO = "Tevatron/browsecomp-plus-corpus"
INDEX_REPO = "Tevatron/browsecomp-plus-indexes"


def _download(repo: str, repo_type: str, patterns: list[str], local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n==> {repo} -> {local_dir}", flush=True)
    snapshot_download(
        repo_id=repo,
        repo_type=repo_type,
        allow_patterns=patterns,
        local_dir=str(local_dir),
        max_workers=4,
    )
    print(f"    done: {repo}", flush=True)


def download_val() -> None:
    _download(
        VAL_REPO,
        "dataset",
        ["validation.jsonl", "examples/test_prediction.jsonl", "README.md"],
        DATA / "validation",
    )


def download_test() -> None:
    """Fetch the released 100-question test set (id and question only)."""
    target = DATA / "test" / "test_questions.jsonl"
    _download(
        TEST_REPO,
        "dataset",
        ["test.jsonl"],
        DATA / "test",
    )
    downloaded = DATA / "test" / "test.jsonl"
    if downloaded.exists():
        target.write_bytes(downloaded.read_bytes())
        print(f"    copied {downloaded.name} -> {target.name}", flush=True)


def download_corpus() -> None:
    _download(
        CORPUS_REPO,
        "dataset",
        ["data/train-*.parquet"],
        DATA / "corpus",
    )


def download_qwen_embeddings() -> None:
    _download(
        INDEX_REPO,
        "dataset",
        ["qwen3-embedding-0.6b/*.pkl"],
        INDEXES / "qwen3-embedding-0.6b",
    )


def download_models() -> None:
    for repo, name in [
        ("Qwen/Qwen3-Embedding-0.6B", "Qwen3-Embedding-0.6B"),
        ("BAAI/bge-base-en-v1.5", "bge-base-en-v1.5"),
    ]:
        _download(
            repo,
            "model",
            [
                "*.json",
                "*.safetensors",
                "*.model",
                "*.txt",
                "*.py",
                "1_Pooling/*",
                "modules.json",
                "sentence_bert_config.json",
                "config_sentence_transformers.json",
            ],
            MODELS / name,
        )


ACTIONS = {
    "val": download_val,
    "test": download_test,
    "corpus": download_corpus,
    "qwen": download_qwen_embeddings,
    "models": download_models,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--what",
        nargs="+",
        default=["all"],
        choices=["all", *ACTIONS.keys()],
        help="components to download",
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    todo = list(ACTIONS) if "all" in args.what else args.what
    for item in todo:
        ACTIONS[item]()

    print("\nAll requested downloads are complete.")
    print(f"Data dir:    {DATA}")
    print(f"Indexes dir: {INDEXES}")
    print(f"Models dir:  {MODELS}")


if __name__ == "__main__":
    sys.exit(main())
