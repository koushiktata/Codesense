"""Chunk: the unit every parser emits and every store indexes.

This is the contract between the parsers (producers) and the stores (consumers).

FR-1.5  preserve source metadata (path, line numbers, PDF page, image reference)
FR-3.6  answers cite evidence by path + line range, which comes from these fields
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any

# Modalities (FR-4.1 cross-modal reasoning needs to know where a chunk came from).
CODE = "code"
TEXT = "text"
IMAGE = "image"
LOG = "log"
MODALITIES = (CODE, TEXT, IMAGE, LOG)

# Chroma metadata values must be scalar; these are the scalar fields we store.
_SCALAR_FIELDS = ("path", "kind", "modality", "start_line", "end_line", "page", "symbol")


@dataclass
class Chunk:
    path: str                       # repo-relative POSIX path, e.g. "src/app/views.py"
    text: str                       # content to embed and keyword-index
    kind: str                       # function, class, module, doc, config, log, test_report, image, ...
    modality: str                   # one of MODALITIES
    start_line: int | None = None   # 1-based, inclusive
    end_line: int | None = None     # 1-based, inclusive
    page: int | None = None         # PDF page number, 1-based
    symbol: str | None = None       # qualified name for code chunks, e.g. "views.ProductDetailView.get"
    metadata: dict[str, Any] = field(default_factory=dict)  # extra scalar fields (e.g. linked_to)

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(f"unknown modality: {self.modality!r}")
        self.path = self.path.replace("\\", "/")

    @property
    def id(self) -> str:
        """Stable id: same source span always maps to the same id, so re-ingest upserts."""
        key = f"{self.path}|{self.start_line}|{self.end_line}|{self.page}|{self.kind}|{self.symbol}"
        return hashlib.sha1(key.encode("utf-8")).hexdigest()

    @property
    def citation(self) -> str:
        """Human-readable evidence reference, e.g. 'src/app/views.py:10-42'."""
        if self.page is not None:
            return f"{self.path}#page={self.page}"
        if self.start_line is not None:
            end = self.end_line if self.end_line is not None else self.start_line
            return f"{self.path}:{self.start_line}-{end}"
        return self.path

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(**data)

    def to_metadata(self) -> dict[str, str | int | float | bool]:
        """Flat, None-free metadata for vector stores (Chroma rejects None and nested values)."""
        meta: dict[str, str | int | float | bool] = {}
        for name in _SCALAR_FIELDS:
            value = getattr(self, name)
            if value is not None:
                meta[name] = value
        for key, value in self.metadata.items():
            if isinstance(value, (str, int, float, bool)) and key not in meta:
                meta[f"x_{key}"] = value
        return meta

    @classmethod
    def from_metadata(cls, text: str, meta: dict[str, Any]) -> Chunk:
        known = {name: meta.get(name) for name in _SCALAR_FIELDS}
        extra = {key[2:]: value for key, value in meta.items() if key.startswith("x_")}
        return cls(text=text, metadata=extra, **known)
