"""Workspace files: the per-repo_id directory holding the fetched repo and its indexes.

Layout:
    <data_dir>/repos/<repo_id>/source/   fetched repository files (code, docs, images, logs)
    <data_dir>/repos/<repo_id>/index/    chroma/, bm25.json, graph.json

FR-1.1/1.2  destination for git clone / ZIP extract
FR-3.5      file-read tool reads source by line range
FR-3.6      verifier checks cited paths and line ranges exist
FR-8.1/8.4  untrusted paths can never escape this repo's directory, so one repo
            can never read another repo's data or the host filesystem
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

MAX_READ_BYTES = 2 * 1024 * 1024   # refuse to read huge files into an LLM prompt
MAX_READ_LINES = 400               # cap per read so a tool call cannot dump a whole file


class WorkspaceError(ValueError):
    """Raised for invalid repo ids, unsafe paths, or unreadable files."""


class Workspace:
    def __init__(self, data_dir: str | Path, repo_id: str) -> None:
        if not _REPO_ID_RE.fullmatch(repo_id):
            raise WorkspaceError(f"invalid repo_id: {repo_id!r}")
        self.repo_id = repo_id
        self.root = Path(data_dir).resolve() / "repos" / repo_id
        self.source_dir = self.root / "source"
        self.index_dir = self.root / "index"

    def create(self) -> None:
        self.source_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

    def exists(self) -> bool:
        return self.root.is_dir()

    def delete(self) -> None:
        if self.root.is_dir():
            shutil.rmtree(self.root)

    def resolve(self, rel_path: str) -> Path:
        """Map a repo-relative path to an absolute path inside source_dir, or raise.

        Rejects absolute paths, '..' escapes and symlinks pointing outside the repo.
        """
        if not rel_path or "\x00" in rel_path:
            raise WorkspaceError("empty or invalid path")
        candidate = Path(rel_path.replace("\\", "/"))
        if candidate.is_absolute() or candidate.drive:
            raise WorkspaceError(f"absolute paths are not allowed: {rel_path!r}")
        base = self.source_dir.resolve()
        resolved = (base / candidate).resolve()
        if not resolved.is_relative_to(base):
            raise WorkspaceError(f"path escapes repository: {rel_path!r}")
        return resolved

    def relative(self, abs_path: Path) -> str:
        """Repo-relative POSIX path for an absolute path inside source_dir (used for citations)."""
        return abs_path.resolve().relative_to(self.source_dir.resolve()).as_posix()

    def is_file(self, rel_path: str) -> bool:
        try:
            return self.resolve(rel_path).is_file()
        except WorkspaceError:
            return False

    def line_count(self, rel_path: str) -> int:
        with self._open_text(rel_path) as fh:
            return sum(1 for _ in fh)

    def read_lines(self, rel_path: str, start: int = 1, end: int | None = None) -> list[tuple[int, str]]:
        """Return [(line_no, text), ...] for the 1-based inclusive range, capped at MAX_READ_LINES."""
        if start < 1 or (end is not None and end < start):
            raise WorkspaceError(f"invalid line range {start}-{end}")
        last = start + MAX_READ_LINES - 1 if end is None else min(end, start + MAX_READ_LINES - 1)
        lines: list[tuple[int, str]] = []
        with self._open_text(rel_path) as fh:
            for number, line in enumerate(fh, start=1):
                if number > last:
                    break
                if number >= start:
                    lines.append((number, line.rstrip("\r\n")))
        return lines

    def _open_text(self, rel_path: str):
        path = self.resolve(rel_path)
        if not path.is_file():
            raise WorkspaceError(f"not a file: {rel_path!r}")
        if path.stat().st_size > MAX_READ_BYTES:
            raise WorkspaceError(f"file too large to read: {rel_path!r}")
        return path.open("r", encoding="utf-8", errors="replace")
