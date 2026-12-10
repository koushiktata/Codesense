# Workspace files: per-repo_id directory for cloned repo and images.
"""Isolated per-repository workspaces.

Layout::

    <workspace_root>/<repo_id>/
        repo/      cloned or extracted source tree
        images/    screenshots and other image inputs

Every path handed out is checked to live strictly inside the workspace root,
and cleanup refuses to delete anything outside it or to follow links.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import uuid
from pathlib import Path

from app.config import get_settings

REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_READ_BYTES = 2 * 1024 * 1024   # never pull a huge file into an LLM prompt
MAX_READ_LINES = 400               # cap per read so one tool call cannot dump a whole file


class WorkspaceError(Exception):
    """Invalid repo_id, path escape, or unsafe cleanup target."""


_WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def validate_repo_id(repo_id: str) -> str:
    if (
        not isinstance(repo_id, str)
        or not REPO_ID_RE.fullmatch(repo_id)
        or repo_id.lower() in _WINDOWS_RESERVED
    ):
        raise WorkspaceError(f"Invalid repo_id: {repo_id!r}")
    return repo_id


def new_repo_id() -> str:
    return uuid.uuid4().hex


def is_within(path: Path, root: Path) -> bool:
    """True if resolved ``path`` is ``root`` itself or below it."""
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def safe_join(base: Path, relative: str | os.PathLike[str]) -> Path:
    """Join ``relative`` onto ``base`` and guarantee the result stays inside ``base``."""
    text = os.fspath(relative)
    if "\x00" in text:
        raise WorkspaceError("NUL byte in path")
    # Treat both separators the same on every platform so a Windows-style
    # path cannot sneak past checks on POSIX (and vice versa).
    normalized = text.replace("\\", "/")
    rel = Path(normalized)
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized) or rel.is_absolute() or rel.anchor:
        raise WorkspaceError(f"Absolute path not allowed: {relative!s}")
    if any(part == ".." for part in normalized.split("/")):
        raise WorkspaceError(f"Path traversal not allowed: {relative!s}")
    candidate = Path(base) / rel
    if not is_within(candidate, base):
        raise WorkspaceError(f"Path escapes workspace: {relative!s}")
    return candidate


def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)  # Python 3.12+
    if isjunction is not None and isjunction(path):
        return True
    # Python 3.11 on Windows: detect junctions / other reparse points via lstat.
    try:
        attrs = getattr(os.lstat(path), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _force_remove(func, path, _exc_info) -> None:
    """rmtree error handler: clear read-only bit (git objects on Windows) and retry."""
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        func(path)
    except FileNotFoundError:
        pass


def remove_tree(target: Path, root: Path) -> None:
    """Delete ``target`` only if it lies strictly inside ``root``. Links are unlinked, never followed."""
    target = Path(target)
    root = Path(root).resolve()
    if not target.exists() and not _is_link(target):
        return
    if _is_link(target):
        # Check the link's own location, not where it points.
        parent = target.parent.resolve()
        if not is_within(parent, root):
            raise WorkspaceError(f"Refusing to remove link outside workspace root: {target}")
        try:
            target.unlink()
        except (IsADirectoryError, PermissionError, OSError):
            os.rmdir(target)  # Windows directory junction / symlink
        return
    resolved = target.resolve()
    if resolved == root or not is_within(resolved, root):
        raise WorkspaceError(f"Refusing to remove path outside workspace root: {target}")
    if resolved.is_dir():
        shutil.rmtree(resolved, onerror=_force_remove)
    else:
        os.chmod(resolved, stat.S_IWRITE | stat.S_IREAD)
        resolved.unlink()


def empty_dir(target: Path, root: Path) -> None:
    """Remove all contents of ``target`` (which must be inside ``root``) but keep the directory."""
    target = Path(target)
    if not target.is_dir():
        return
    for child in target.iterdir():
        remove_tree(child, root)


class Workspace:
    """A single repository's isolated directory tree."""

    def __init__(self, root: Path, repo_id: str):
        self.repo_id = validate_repo_id(repo_id)
        self.root = Path(root).resolve()
        self.path = self.root / self.repo_id

    @property
    def repo_dir(self) -> Path:
        return self.path / "repo"

    @property
    def images_dir(self) -> Path:
        return self.path / "images"

    def exists(self) -> bool:
        return self.path.is_dir()

    def resolve(self, relative: str | os.PathLike[str]) -> Path:
        """Resolve a repo-relative path inside ``repo_dir`` safely."""
        return safe_join(self.repo_dir, relative)

    def reset_repo_dir(self) -> Path:
        """Ensure ``repo_dir`` exists and is empty (used before re-fetching)."""
        if self.repo_dir.exists() or _is_link(self.repo_dir):
            remove_tree(self.repo_dir, self.root)
        self.repo_dir.mkdir(parents=True)
        return self.repo_dir

    def cleanup(self) -> None:
        remove_tree(self.path, self.root)

    # ---- read side: agent file-read tool (FR-3.5) and citation verifier (FR-3.6) ----

    @property
    def index_dir(self) -> Path:
        return self.path / "index"

    def source_root(self) -> Path:
        """Root that chunk paths are relative to (manifest ``source_root``, e.g. repo/<top-dir> for ZIPs)."""
        manifest = self.index_dir / "manifest.json"
        if manifest.is_file():
            root = json.loads(manifest.read_text(encoding="utf-8")).get("source_root")
            if root:
                return safe_join(self.path, root)
        return self.repo_dir

    def resolve_source(self, relative: str) -> Path:
        """Resolve a chunk/citation path. "images/..." are uploaded screenshots; the rest is source."""
        normalized = str(relative).replace("\\", "/")
        if normalized.startswith("images/"):
            return safe_join(self.images_dir, normalized[len("images/"):])
        return safe_join(self.source_root(), normalized)

    def is_file(self, relative: str) -> bool:
        try:
            return self.resolve_source(relative).is_file()
        except WorkspaceError:
            return False

    def line_count(self, relative: str) -> int:
        with self._open_text(relative) as fh:
            return sum(1 for _ in fh)

    def read_lines(self, relative: str, start: int = 1, end: int | None = None) -> list[tuple[int, str]]:
        """[(line_no, text), ...] for the 1-based inclusive range, capped at MAX_READ_LINES."""
        if start < 1 or (end is not None and end < start):
            raise WorkspaceError(f"Invalid line range {start}-{end}")
        last = start + MAX_READ_LINES - 1 if end is None else min(end, start + MAX_READ_LINES - 1)
        out: list[tuple[int, str]] = []
        with self._open_text(relative) as fh:
            for number, line in enumerate(fh, start=1):
                if number > last:
                    break
                if number >= start:
                    out.append((number, line.rstrip("\r\n")))
        return out

    def _open_text(self, relative: str):
        path = self.resolve_source(relative)
        if not path.is_file():
            raise WorkspaceError(f"Not a file: {relative!s}")
        if path.stat().st_size > MAX_READ_BYTES:
            raise WorkspaceError(f"File too large to read: {relative!s}")
        return path.open("r", encoding="utf-8", errors="replace")

    def __repr__(self) -> str:
        return f"Workspace(repo_id={self.repo_id!r}, path={str(self.path)!r})"


class WorkspaceManager:
    """Creates, looks up and deletes per-repo workspaces under one root directory."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root if root is not None else get_settings().workspace_root).resolve()

    def _ensure_root(self) -> None:
        if _is_link(self.root):
            raise WorkspaceError(f"Workspace root must not be a link: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, repo_id: str | None = None) -> Workspace:
        """Create a fresh workspace. Fails if one already exists for ``repo_id``."""
        self._ensure_root()
        ws = Workspace(self.root, repo_id if repo_id is not None else new_repo_id())
        try:
            ws.path.mkdir()
        except FileExistsError as exc:
            raise WorkspaceError(f"Workspace already exists for repo_id {ws.repo_id!r}") from exc
        ws.repo_dir.mkdir()
        ws.images_dir.mkdir()
        return ws

    def get(self, repo_id: str) -> Workspace:
        ws = Workspace(self.root, repo_id)
        if not ws.exists():
            raise WorkspaceError(f"No workspace for repo_id {repo_id!r}")
        return ws

    def get_or_create(self, repo_id: str) -> Workspace:
        ws = Workspace(self.root, repo_id)
        return ws if ws.exists() else self.create(repo_id)

    def delete(self, repo_id: str) -> bool:
        ws = Workspace(self.root, repo_id)
        if not ws.exists() and not _is_link(ws.path):
            return False
        ws.cleanup()
        return True

    def list_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(
            p.name for p in self.root.iterdir()
            if p.is_dir() and not _is_link(p) and REPO_ID_RE.fullmatch(p.name)
        )
