"""Vector store: semantic search over one repo's chunks.

Read side of what the pipeline persisted in <workspace>/index/:
  chroma/          ChromaDB collection "repo_<repo_id>" (written by app.ingest.embedder.write_chroma)
  embeddings.npy   row i = chunk i of chunks.jsonl (fallback when Chroma is unavailable)

FR-3.3  semantic/vector retrieval, one of the complementary strategies
FR-3.4  metadata filters (modality, kind, path, symbol, language) for code-aware retrieval
FR-8.4  one Chroma directory per repo_id, so a query can never see another repo; telemetry off
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from app.ingest.chunk import Chunk
from app.stores import Hit

FILTER_FIELDS = ("path", "kind", "modality", "symbol", "language")


def chroma_client(path: Path):
    """The one way to open a Chroma directory. Writer and reader must use identical settings,
    because Chroma refuses a second client on the same path with different settings."""
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))


def collection_name(repo_id: str) -> str:
    return f"repo_{repo_id}"[:63]


def check_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    filters = filters or {}
    unknown = set(filters) - set(FILTER_FIELDS)
    if unknown:
        raise ValueError(f"Unsupported filter field(s): {sorted(unknown)}; allowed: {FILTER_FIELDS}")
    return filters


def matches(chunk: Chunk, filters: dict[str, Any]) -> bool:
    """Equality, or membership when the filter value is a list."""
    for key, want in filters.items():
        have = getattr(chunk, key)
        if isinstance(want, (list, tuple, set)) and have not in want:
            return False
        if not isinstance(want, (list, tuple, set)) and have != want:
            return False
    return True


def _chroma_where(filters: dict[str, Any]) -> dict[str, Any] | None:
    clauses = [{k: {"$in": list(v)} if isinstance(v, (list, tuple, set)) else v} for k, v in filters.items()]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class VectorStore:
    def __init__(self, index_dir: Path, repo_id: str, chunks: Sequence[Chunk], embedder) -> None:
        self._chunks = list(chunks)
        self._by_id = {c.id: c for c in self._chunks}
        self._embedder = embedder
        self._collection = None
        self._matrix: np.ndarray | None = None
        try:
            col = chroma_client(index_dir / "chroma").get_collection(collection_name(repo_id))
            if col.count() == len(self._chunks):
                self._collection = col
        except Exception:
            pass  # chromadb missing or collection not written: use the numpy fallback
        if self._collection is None and (index_dir / "embeddings.npy").is_file():
            matrix = np.load(index_dir / "embeddings.npy")
            if matrix.shape[0] == len(self._chunks):
                self._matrix = matrix

    @property
    def backend(self) -> str:
        return "chroma" if self._collection is not None else "numpy" if self._matrix is not None else "none"

    def search(self, query: str, k: int = 10, filters: dict[str, Any] | None = None) -> list[Hit]:
        filters = check_filters(filters)
        if not query.strip() or not self._chunks or self.backend == "none":
            return []
        vector = np.asarray(self._embedder.encode([query])[0], dtype=np.float32)
        if self._collection is not None:
            return self._search_chroma(vector, k, filters)
        return self._search_numpy(vector, k, filters)

    def _search_chroma(self, vector: np.ndarray, k: int, filters: dict[str, Any]) -> list[Hit]:
        result = self._collection.query(
            query_embeddings=[vector.tolist()],
            n_results=min(k, len(self._chunks)),
            where=_chroma_where(filters),
            include=["distances"],
        )
        return [
            Hit(self._by_id[cid], 1.0 - float(dist), "vector")
            for cid, dist in zip(result["ids"][0], result["distances"][0])
            if cid in self._by_id
        ]

    def _search_numpy(self, vector: np.ndarray, k: int, filters: dict[str, Any]) -> list[Hit]:
        scores = self._matrix @ vector  # rows are L2-normalised by the embedder -> cosine
        hits: list[Hit] = []
        for i in np.argsort(-scores):
            if matches(self._chunks[i], filters):
                hits.append(Hit(self._chunks[i], float(scores[i]), "vector"))
                if len(hits) == k:
                    break
        return hits
