"""Rerank speed benchmark: CPU vs CUDA CrossEncoder on a real 40-pair batch.

Run with the overlay venv for the CUDA leg:
    .venv-cu/Scripts/python.exe scripts/bench_rerank.py
and with the base env python for the CPU reference number.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
from sentence_transformers import CrossEncoder  # noqa: E402

from app.retrieval.corpus import CorpusStore  # noqa: E402
from config import Settings  # noqa: E402

print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"device: {torch.cuda.get_device_name(0)}")

settings = Settings()
store = CorpusStore(settings.sparse_db)
query = "Norman Mapeza football coach full name"

# Pull real passages without loading the embedding retrievers: reuse the
# reranker only, and take passages from a hand-run BM25-ish sample via the
# unified manager would load models — instead grab arbitrary corpus docs.
import sqlite3  # noqa: E402

conn = sqlite3.connect(f"file:{settings.sparse_db.as_posix()}?mode=ro", uri=True)
doc_ids = [r[0] for r in conn.execute("SELECT docid FROM docs LIMIT 40").fetchall()]
texts = [(store.get(d) or {}).get("text", "")[:1500] or " " for d in doc_ids]
pairs = [(query, t) for t in texts]
print(f"pairs: {len(pairs)}")

device = "cuda" if torch.cuda.is_available() else "cpu"
ce = CrossEncoder(str(settings.rerank_model), device=device, max_length=512)
# warmup
ce.predict(pairs[:4], batch_size=4)
t0 = time.time()
ce.predict(pairs, batch_size=16)
elapsed = time.time() - t0
print(f"rerank 40 pairs on {device}: {elapsed:.2f}s  (CPU reference: 7.3s)")
