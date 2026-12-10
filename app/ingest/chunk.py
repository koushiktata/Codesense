"""Chunk model shared by every parser: path, line range, kind, modality, text + metadata."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    path: str            # repo-relative POSIX path
    start_line: int      # 1-based, inclusive
    end_line: int
    kind: str            # function, class, module, url_map, template, doc_section, config, traceback, test_case, log, image, text
    modality: str        # code, doc, config, log, test, image
    text: str
    symbol: str | None = None
    language: str | None = None
    metadata: dict = field(default_factory=dict)
    id: str = ""

    def __post_init__(self):
        if not self.id:
            key = f"{self.path}:{self.start_line}:{self.end_line}:{self.kind}:{self.symbol}"
            self.id = hashlib.sha1(key.encode()).hexdigest()[:16]

    def embed_text(self, limit: int = 2000) -> str:
        head = " ".join(x for x in (self.path, self.kind, self.symbol or "") if x)
        return f"{head}\n{self.text}"[:limit]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def window_chunks(path: str, text: str, kind: str, modality: str, *, language: str | None = None,
                  size: int = 60, overlap: int = 10, start: int = 1, symbol: str | None = None,
                  metadata: dict | None = None) -> list[Chunk]:
    """Split text into overlapping line windows (start = line number of text's first line)."""
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        part = lines[i:i + size]
        if any(line.strip() for line in part):
            out.append(Chunk(path, start + i, start + i + len(part) - 1, kind, modality, "\n".join(part),
                             symbol=symbol, language=language, metadata=dict(metadata or {})))
        if i + size >= len(lines):
            break
        i += size - overlap
    return out
