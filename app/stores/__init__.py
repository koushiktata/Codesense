"""Embedded stores, one isolated set per repo_id (see ARCHITECTURE.md, Stores)."""

from __future__ import annotations

from dataclasses import dataclass

from app.ingest.chunk import Chunk


@dataclass
class Hit:
    """One retrieval result. `retriever` records which strategy found it (FR-3.3)."""

    chunk: Chunk
    score: float
    retriever: str  # "vector" | "bm25"
