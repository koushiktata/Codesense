"""Embeddings: all-MiniLM-L6-v2 via sentence-transformers, with an offline hashing fallback."""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.config import get_settings

DIM = 384
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")


class HashEmbedder:
    """Deterministic bag-of-tokens hashing embedder (no model download). Same dim as MiniLM."""
    name = "hash"

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in TOKEN.findall(t.lower()):
                for part in {tok, *tok.split("_")}:
                    h = int.from_bytes(hashlib.md5(part.encode()).digest()[:4], "little")
                    out[i, h % DIM] += 1.0 if h & 1 << 31 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class STEmbedder:
    def __init__(self, model: str):
        os.environ.setdefault("USE_TF", "0")             # avoid importing a broken/unused TensorFlow
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)
        self.name = model

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False).astype(np.float32)


@lru_cache(maxsize=2)
def get_embedder(backend: str | None = None):
    s = get_settings()
    backend = backend or s.embedding_backend
    if backend != "hash":
        try:
            return STEmbedder(s.embedding_model or "all-MiniLM-L6-v2")
        except Exception:
            pass  # fall back below; manifest records which backend was used
    return HashEmbedder()


def write_chroma(index_dir: Path, repo_id: str, chunks, vectors: np.ndarray) -> bool:
    """Persist vectors + metadata to a per-repo ChromaDB collection. Returns False if chromadb is unavailable."""
    try:
        import chromadb  # noqa: F401
    except Exception:
        return False
    from app.stores.vector import chroma_client, collection_name  # same settings as the reader (FR-8.4)

    client = chroma_client(index_dir / "chroma")
    name = collection_name(repo_id)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 1000):
        batch = chunks[i:i + 1000]
        col.add(ids=[c.id for c in batch], embeddings=vectors[i:i + 1000].tolist(),
                documents=[c.text for c in batch],
                metadatas=[{"path": c.path, "start_line": c.start_line, "end_line": c.end_line, "kind": c.kind,
                            "modality": c.modality, "symbol": c.symbol or "", "language": c.language or ""}
                           for c in batch])
    return True
