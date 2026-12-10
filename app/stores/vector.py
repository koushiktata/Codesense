"""ChromaDB vector store: semantic retrieval over chunks, one collection per repo_id.

Embeddings are computed by the Embedder (app/ingest/embedder.py) and passed in, so
this store never loads a model itself and ingest/query use the same embedding space.

FR-3.3  semantic/vector retrieval (one of the two+ complementary strategies)
FR-3.4  metadata filtering by modality / kind / path for code-aware retrieval
FR-1.5  chunk metadata (path, lines, page, image ref) stored alongside each vector
FR-8.4  each repo_id has its own Chroma directory, so queries cannot cross repos
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import chromadb
from chromadb.config import Settings

from app.ingest.chunk import Chunk
from app.stores import Hit
from app.stores.workspace import Workspace

_COLLECTION = "chunks"
_BATCH = 1000
_FILTER_FIELDS = {"path", "kind", "modality", "symbol"}


def build_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Turn {"modality": "code", "kind": ["function", "class"]} into a Chroma where clause."""
    if not filters:
        return None
    clauses = []
    for key, value in filters.items():
        if key not in _FILTER_FIELDS:
            raise ValueError(f"unsupported filter field: {key!r}")
        if isinstance(value, (list, tuple, set)):
            clauses.append({key: {"$in": list(value)}})
        else:
            clauses.append({key: value})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class VectorStore:
    def __init__(self, workspace: Workspace) -> None:
        workspace.index_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(workspace.index_dir / "chroma"),
            settings=Settings(anonymized_telemetry=False),  # FR-8.4: no data to third parties
        )
        self._collection = self._client.get_or_create_collection(
            name=_COLLECTION,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # vectors always come from our Embedder
        )

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for i in range(0, len(chunks), _BATCH):
            batch = chunks[i : i + _BATCH]
            self._collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.to_metadata() for c in batch],
                embeddings=[list(e) for e in embeddings[i : i + _BATCH]],
            )

    def query(
        self,
        embedding: Sequence[float],
        k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[Hit]:
        if self.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=min(k, self.count()),
            where=build_where(filters),
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            hits.append(Hit(Chunk.from_metadata(text, meta), 1.0 - distance, "vector"))
        return hits

    def get(self, ids: Sequence[str]) -> list[Chunk]:
        if not ids:
            return []
        result = self._collection.get(ids=list(ids), include=["documents", "metadatas"])
        return [Chunk.from_metadata(t, m) for t, m in zip(result["documents"], result["metadatas"])]

    def count(self) -> int:
        return self._collection.count()
