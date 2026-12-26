"""Build the sparse, dense and instruction-aware indexes.

Examples:
    python scripts/build_indexes.py --sparse
    python scripts/build_indexes.py --dense --limit 2000
    python scripts/build_indexes.py --instruction
    python scripts/build_indexes.py --all --overwrite
"""
from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402

CORPUS_GLOB = "data/train-*.parquet"


def parquet_files() -> list[Path]:
    files = sorted(settings.corpus_dir.glob(CORPUS_GLOB))
    if not files:
        # Allow an alternative flat layout.
        files = sorted(settings.corpus_dir.glob("*.parquet"))
    if not files:
        raise SystemExit(
            f"No corpus parquet files found under {settings.corpus_dir}. "
            "Run: python scripts/download_data.py --what corpus"
        )
    return files


def iter_batches(batch_size: int = 512):
    for path in parquet_files():
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=["docid", "text", "url"], batch_size=batch_size):
            data = batch.to_pydict()
            for docid, text, url in zip(data["docid"], data["text"], data["url"]):
                if docid is None or text is None:
                    continue
                yield str(docid), str(text), str(url or "")


# ----------------------------------------------------------------------- sparse
def build_sparse(overwrite: bool = False) -> None:
    db_path = settings.sparse_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists() and not overwrite:
        print(f"[sparse] {db_path} already exists; use --overwrite to rebuild.")
        return
    tmp_path = db_path.with_suffix(".building.sqlite3")
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(tmp_path) + suffix)
        if candidate.exists():
            candidate.unlink()
    if db_path.exists():
        db_path.unlink()

    print(f"[sparse] building {db_path} from {len(parquet_files())} parquet shard(s)")
    conn = sqlite3.connect(tmp_path)
    conn.executescript(
        """
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;
        PRAGMA cache_size = -400000;
        CREATE TABLE docs (
            rowid INTEGER PRIMARY KEY,
            docid TEXT NOT NULL UNIQUE,
            text TEXT NOT NULL,
            url TEXT
        );
        CREATE VIRTUAL TABLE docs_fts USING fts5(
            text,
            content='docs',
            content_rowid='rowid',
            tokenize='porter unicode61'
        );
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        """
    )
    insert = "INSERT OR IGNORE INTO docs(docid, text, url) VALUES (?, ?, ?)"
    batch: list[tuple[str, str, str]] = []
    total = 0
    started = time.time()
    for docid, text, url in tqdm(iter_batches(512), desc="docs", unit="doc"):
        batch.append((docid, text, url))
        if len(batch) >= 1000:
            conn.executemany(insert, batch)
            total += len(batch)
            batch.clear()
            if total % 10000 == 0:
                conn.commit()
    if batch:
        conn.executemany(insert, batch)
        total += len(batch)
    conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    print(f"[sparse] loaded {count:,} documents; building FTS5 index...")
    # External-content FTS5 tables must be populated through the 'rebuild'
    # command; writing to docs_fts directly would leave the index and the
    # content table out of sync.
    conn.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild')")
    conn.commit()
    conn.execute("INSERT INTO docs_fts(docs_fts) VALUES('optimize')")
    conn.execute("PRAGMA optimize")
    meta = {
        "documents": count,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": "SQLite FTS5 (porter unicode61, Okapi BM25)",
        "source_files": [p.name for p in parquet_files()],
        "build_seconds": round(time.time() - started, 1),
    }
    conn.executemany(
        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
        [(key, json.dumps(value)) for key, value in meta.items()],
    )
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.commit()
    conn.close()

    # Atomic-ish swap.
    if db_path.exists():
        db_path.unlink()
    tmp_path.replace(db_path)
    for suffix in ("-wal", "-shm"):
        candidate = Path(str(db_path) + suffix)
        if candidate.exists():
            candidate.unlink()
    print(f"[sparse] done: {db_path} ({db_path.stat().st_size / 1e9:.2f} GB)")


# ------------------------------------------------------------------------ dense
def _resolve_model(path_value: str, fallback: str) -> str:
    path = Path(path_value)
    if path.exists() and (path / "config.json").exists():
        return str(path)
    return fallback


def build_dense(limit: int | None = None, overwrite: bool = False, save_embeddings: bool = False) -> None:
    out_dir = settings.bge_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.faiss"
    if index_path.exists() and not overwrite:
        print(f"[dense] {index_path} already exists; use --overwrite to rebuild.")
        return

    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    model_path = _resolve_model(settings.bge_model, "BAAI/bge-base-en-v1.5")
    device = settings.retriever_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[dense] model={model_path} device={device} max_length={settings.bge_max_length}")
    model = SentenceTransformer(model_path, device=device)
    model.max_seq_length = settings.bge_max_length

    texts: list[str] = []
    docids: list[str] = []

    def flush():
        nonlocal texts
        if not texts:
            return None
        with torch.inference_mode():
            emb = model.encode(
                texts,
                batch_size=settings.bge_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        texts = []
        return np.asarray(emb, dtype=np.float32)

    chunks: list[np.ndarray] = []
    batch_texts: list[str] = []
    batch_ids: list[str] = []
    started = time.time()
    progress = tqdm(total=limit, desc="encode", unit="doc") if limit else tqdm(desc="encode", unit="doc")
    for docid, text, _ in iter_batches(512):
        if limit and len(docids) + len(batch_ids) >= limit:
            break
        batch_texts.append(text[:3000])
        batch_ids.append(docid)
        if len(batch_texts) >= settings.bge_batch_size * 4:
            texts = batch_texts
            emb = flush()
            if emb is not None:
                chunks.append(emb)
            docids.extend(batch_ids)
            progress.update(len(batch_ids))
            batch_texts, batch_ids = [], []
    if batch_texts:
        texts = batch_texts
        emb = flush()
        if emb is not None:
            chunks.append(emb)
        docids.extend(batch_ids)
        progress.update(len(batch_ids))
    progress.close()

    if not chunks:
        raise SystemExit("[dense] No documents encoded.")
    embeddings = np.vstack(chunks).astype(np.float32)
    dim = int(embeddings.shape[1])
    print(f"[dense] encoded {len(docids):,} docs, dim={dim}; building FAISS index")
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(embeddings))
    # faiss cannot open non-ASCII paths on Windows; serialise through memory.
    index_path.write_bytes(faiss.serialize_index(index).tobytes())
    (out_dir / "docids.json").write_text(json.dumps(docids), encoding="utf-8")
    if save_embeddings:
        np.save(out_dir / "embeddings.npy", embeddings.astype(np.float16))
    meta = {
        "model": Path(model_path).name,
        "model_path": model_path,
        "dim": dim,
        "documents": len(docids),
        "max_length": settings.bge_max_length,
        "query_instruction": "Represent this sentence for searching relevant passages: ",
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.time() - started, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[dense] done: {index_path} ({index_path.stat().st_size / 1e6:.0f} MB)")


# ------------------------------------------------------------------ instruction
def _load_embeddings_pickle(path: Path):
    """Load a (embeddings, docids) shard without executing arbitrary code.

    The shards are downloaded artifacts, so only numpy reconstruction is
    permitted by the unpickler.
    """

    class _NumpyOnlyUnpickler(pickle.Unpickler):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.multiarray", "scalar"),
            ("numpy._core.multiarray", "scalar"),
        }

        def find_class(self, module, name):
            if (module, name) in self.allowed:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"Blocked global in embeddings shard: {module}.{name}")

    with open(path, "rb") as fh:
        return _NumpyOnlyUnpickler(fh).load()


def build_instruction(overwrite: bool = False) -> None:
    out_dir = settings.qwen_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.faiss"
    if index_path.exists() and not overwrite:
        print(f"[instruction] {index_path} already exists; use --overwrite to rebuild.")
        return

    import faiss

    shard_root = settings.indexes_dir / "qwen3-embedding-0.6b"
    shards = sorted(shard_root.rglob("corpus.shard*.pkl"))
    if not shards:
        raise SystemExit(
            f"[instruction] No qwen shards under {shard_root}. "
            "Run: python scripts/download_data.py --what qwen"
        )
    matrices: list[np.ndarray] = []
    docids: list[str] = []
    for shard in shards:
        print(f"[instruction] loading {shard.name}")
        embeddings, ids = _load_embeddings_pickle(shard)
        matrices.append(np.asarray(embeddings, dtype=np.float32))
        docids.extend(str(x) for x in ids)
    matrix = np.vstack(matrices)
    if matrix.shape[0] != len(docids):
        raise SystemExit("[instruction] Embedding/docid count mismatch.")
    # Keep the first occurrence of each docid.
    seen: set[str] = set()
    keep: list[int] = []
    for index, doc_id in enumerate(docids):
        if doc_id not in seen:
            seen.add(doc_id)
            keep.append(index)
    if len(keep) != len(docids):
        print(f"[instruction] de-duplicated {len(docids) - len(keep)} docids")
        matrix = matrix[keep]
        docids = [docids[i] for i in keep]

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = (matrix / norms).astype(np.float32)

    dim = int(matrix.shape[1])
    print(f"[instruction] building FAISS index: {matrix.shape[0]:,} x {dim}")
    index = faiss.IndexFlatIP(dim)
    index.add(np.ascontiguousarray(matrix))
    index_path.write_bytes(faiss.serialize_index(index).tobytes())
    (out_dir / "docids.json").write_text(json.dumps(docids), encoding="utf-8")
    meta = {
        "model": "Qwen3-Embedding-0.6B",
        "model_path": settings.qwen_model,
        "dim": dim,
        "documents": len(docids),
        "source": "Tevatron/browsecomp-plus-indexes",
        "query_instruction": (
            "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
            "Query: "
        ),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[instruction] done: {index_path} ({index_path.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse", action="store_true", help="build the SQLite FTS5/BM25 index")
    parser.add_argument("--dense", action="store_true", help="build BGE dense embeddings + FAISS")
    parser.add_argument("--instruction", action="store_true", help="build Qwen3 FAISS index")
    parser.add_argument("--all", action="store_true", help="build all three")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="limit documents for a quick dense build")
    parser.add_argument("--save-embeddings", action="store_true")
    args = parser.parse_args()

    if not (args.sparse or args.dense or args.instruction or args.all):
        args.sparse = args.dense = args.instruction = True
    if args.all:
        args.sparse = args.dense = args.instruction = True

    if args.sparse:
        build_sparse(overwrite=args.overwrite)
    if args.instruction:
        build_instruction(overwrite=args.overwrite)
    if args.dense:
        build_dense(limit=args.limit, overwrite=args.overwrite, save_embeddings=args.save_embeddings)


if __name__ == "__main__":
    main()
