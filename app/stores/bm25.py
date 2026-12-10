"""BM25 keyword store (rank_bm25), one index per repo_id.

Persisted as JSON (chunks + token lists) and rebuilt in memory on load, so nothing
is ever unpickled from disk.

FR-3.3  keyword/BM25 retrieval, complementary to vector search (exact identifiers,
        error strings and file names that embeddings blur)
FR-3.4  code-aware tokenizer: splits snake_case, camelCase and dotted names so
        "ProductDetailView" matches "product detail view" and vice versa
FR-8.4  one index file per repo_id
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from rank_bm25 import BM25Okapi

from app.ingest.chunk import Chunk
from app.stores import Hit
from app.stores.workspace import Workspace

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_FILTER_FIELDS = {"path", "kind", "modality", "symbol"}


def tokenize(text: str) -> list[str]:
    """Code-aware tokens: each identifier plus its snake/camel parts, lowercased."""
    tokens: list[str] = []
    for word in _WORD_RE.findall(text):
        lower = word.lower()
        tokens.append(lower)
        parts = [p.lower() for piece in word.split("_") if piece for p in _CAMEL_RE.findall(piece)]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def _matches(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, value in filters.items():
        if key not in _FILTER_FIELDS:
            raise ValueError(f"unsupported filter field: {key!r}")
        actual = getattr(chunk, key)
        if isinstance(value, (list, tuple, set)):
            if actual not in value:
                return False
        elif actual != value:
            return False
    return True


class BM25Store:
    def __init__(self, workspace: Workspace) -> None:
        self._file = workspace.index_dir / "bm25.json"
        self._chunks: list[Chunk] = []
        self._index: BM25Okapi | None = None

    def build(self, chunks: Sequence[Chunk]) -> None:
        """Index all chunks for the repo and persist. Replaces any previous index."""
        self._chunks = list(chunks)
        tokens = [tokenize(c.text) for c in self._chunks]
        self._index = BM25Okapi(tokens) if self._chunks else None
        self._file.parent.mkdir(parents=True, exist_ok=True)
        payload = {"chunks": [c.to_dict() for c in self._chunks], "tokens": tokens}
        self._file.write_text(json.dumps(payload), encoding="utf-8")

    def load(self) -> bool:
        """Load a persisted index. Returns False if the repo has not been indexed yet."""
        if not self._file.is_file():
            return False
        payload = json.loads(self._file.read_text(encoding="utf-8"))
        self._chunks = [Chunk.from_dict(c) for c in payload["chunks"]]
        self._index = BM25Okapi(payload["tokens"]) if self._chunks else None
        return True

    def search(self, query: str, k: int = 10, filters: dict[str, Any] | None = None) -> list[Hit]:
        query_tokens = tokenize(query)
        if self._index is None or not query_tokens:
            return []
        scores = self._index.get_scores(query_tokens)
        ranked = sorted(range(len(self._chunks)), key=lambda i: scores[i], reverse=True)
        hits: list[Hit] = []
        for i in ranked:
            if scores[i] <= 0:
                break
            if _matches(self._chunks[i], filters):
                hits.append(Hit(self._chunks[i], float(scores[i]), "bm25"))
                if len(hits) == k:
                    break
        return hits

    def count(self) -> int:
        return len(self._chunks)
