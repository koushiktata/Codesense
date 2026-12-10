"""Embedded stores, one isolated set per repo_id (ARCHITECTURE.md, "Stores").

The ingestion pipeline writes the index; this package is the read side the agent uses:

    index = get_index(repo_id)
    index.hybrid_search("where is the voucher form built?", k=8, filters={"modality": "code"})
    index.graph.flow("url:basket:summary")       # FR-5.1
    index.graph.impact("symbol:app.views.f")     # FR-5.2
    index.workspace.read_lines("app/views.py", 10, 40)

FR-3.3  hybrid retrieval: vector + BM25 fused with reciprocal rank fusion, plus graph traversal
FR-8.4  every RepoIndex is bound to one workspace; nothing is shared across repo_ids
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.ingest.chunk import Chunk


@dataclass
class Hit:
    """One retrieval result. ``retriever`` records which strategy found it (FR-3.3)."""

    chunk: Chunk
    score: float
    retriever: str  # "vector" | "bm25" | "hybrid"


# Submodules import Hit from here, so they are imported after it is defined.
from app.stores.bm25 import BM25Store  # noqa: E402
from app.stores.graph import CodeGraph  # noqa: E402
from app.stores.vector import VectorStore  # noqa: E402
from app.stores.workspace import Workspace, WorkspaceError, WorkspaceManager  # noqa: E402

RRF_K = 60  # standard reciprocal-rank-fusion constant


class IndexNotReady(LookupError):
    """The repository has not been (successfully) ingested yet."""


class RepoIndex:
    """All stores for one ingested repository."""

    def __init__(self, workspace: Workspace) -> None:
        index_dir = workspace.index_dir
        manifest_file = index_dir / "manifest.json"
        if not manifest_file.is_file():
            raise IndexNotReady(f"Repository {workspace.repo_id!r} has no index yet")
        self.manifest: dict[str, Any] = json.loads(manifest_file.read_text(encoding="utf-8"))
        if self.manifest.get("status") != "completed" or not (index_dir / "chunks.jsonl").is_file():
            raise IndexNotReady(f"Repository {workspace.repo_id!r} ingestion is not completed")

        self.workspace = workspace
        with open(index_dir / "chunks.jsonl", encoding="utf-8") as fh:
            self.chunks = [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]
        self.by_id = {c.id: c for c in self.chunks}
        self.vector = VectorStore(index_dir, workspace.repo_id, self.chunks, _query_embedder(self.manifest))
        self.bm25 = BM25Store(self.chunks)
        self.graph = CodeGraph.load(index_dir / "graph.json", self.chunks)

    def hybrid_search(self, query: str, k: int = 8, filters: dict[str, Any] | None = None) -> list[Hit]:
        """Vector + BM25 fused by reciprocal rank, so a chunk ranked well by either surfaces."""
        pool = max(k * 3, 20)
        fused: dict[str, float] = {}
        for hits in (self.vector.search(query, pool, filters), self.bm25.search(query, pool, filters)):
            for rank, hit in enumerate(hits):
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1.0 / (RRF_K + rank + 1)
        best = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
        return [Hit(self.by_id[cid], score, "hybrid") for cid, score in best]

    def linked(self, chunk: Chunk) -> list[tuple[str, Chunk]]:
        """Cross-modal neighbours recorded by the linker in chunk.metadata["links"] (FR-4.1)."""
        out = []
        for link in chunk.metadata.get("links", []):
            target = self.by_id.get(link.get("target", ""))
            if target is not None:
                out.append((link["relation"], target))
        return out


def _query_embedder(manifest: dict[str, Any]):
    """Embed queries with the same backend the repo was indexed with, or scores are meaningless."""
    from app.ingest.embedder import get_embedder

    return get_embedder("hash" if manifest.get("embedding_model") == "hash" else None)


_cache: dict[tuple[str, str], tuple[float, RepoIndex]] = {}
_lock = threading.Lock()


def get_index(repo_id: str, root: Path | None = None) -> RepoIndex:
    """Load (or reuse) the index for repo_id. Reloads automatically after a re-ingest.

    Raises WorkspaceError for an invalid/unknown repo_id and IndexNotReady before ingestion completes.
    """
    workspace = WorkspaceManager(root).get(repo_id)
    manifest = workspace.index_dir / "manifest.json"
    stamp = manifest.stat().st_mtime if manifest.is_file() else -1.0
    key = (str(workspace.root), repo_id)
    with _lock:
        cached = _cache.get(key)
        if cached and cached[0] == stamp:
            return cached[1]
    index = RepoIndex(workspace)
    with _lock:
        _cache[key] = (stamp, index)
    return index


__all__ = ["Hit", "IndexNotReady", "RepoIndex", "Workspace", "WorkspaceError", "WorkspaceManager", "get_index"]
