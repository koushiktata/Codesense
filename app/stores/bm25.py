"""BM25 keyword store (rank_bm25) over one repo's chunks, built in memory from chunks.jsonl.

FR-3.3  keyword/BM25 retrieval, complementary to vector search: exact identifiers,
        error messages, URL names and file names that embeddings blur
FR-3.4  code-aware tokenizer: splits snake_case, camelCase and dotted names, so
        "BasketView" matches "basket view" and "get_voucher_form" matches "voucher form"
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from rank_bm25 import BM25Okapi

from app.ingest.chunk import Chunk
from app.stores import Hit
from app.stores.vector import check_filters, matches

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Each identifier lowercased, plus its snake_case / camelCase parts."""
    tokens: list[str] = []
    for word in _WORD_RE.findall(text):
        tokens.append(word.lower())
        parts = [p.lower() for piece in word.split("_") if piece for p in _CAMEL_RE.findall(piece)]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def document(chunk: Chunk) -> str:
    """What BM25 indexes: path and symbol too, so file and function names are searchable."""
    return f"{chunk.path} {chunk.symbol or ''} {chunk.text}"


class BM25Store:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._index = BM25Okapi([tokenize(document(c)) for c in self._chunks]) if self._chunks else None

    def search(self, query: str, k: int = 10, filters: dict[str, Any] | None = None) -> list[Hit]:
        filters = check_filters(filters)
        terms = tokenize(query)
        if self._index is None or not terms:
            return []
        scores = self._index.get_scores(terms)
        hits: list[Hit] = []
        for i in sorted(range(len(self._chunks)), key=scores.__getitem__, reverse=True):
            if scores[i] <= 0:
                break
            if matches(self._chunks[i], filters):
                hits.append(Hit(self._chunks[i], float(scores[i]), "bm25"))
                if len(hits) == k:
                    break
        return hits
