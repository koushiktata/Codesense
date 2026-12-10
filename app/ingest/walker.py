"""Walk a source tree and classify each file for a parser. Never follows links or executes anything."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

SKIP_DIRS = {
    ".git", ".hg", ".svn", "venv", ".venv", "env", "node_modules", "build", "dist", "__pycache__",
    "migrations", ".tox", ".nox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "site-packages",
    ".idea", ".vscode", "htmlcov", ".eggs", "bower_components", "vendor",
}
SKIP_SUFFIXES = (".min.js", ".min.css", ".map", ".lock", "-lock.json", ".pyc")
EXT = {
    ".py": "python",
    ".html": "template", ".htm": "template", ".jinja": "template", ".j2": "template",
    ".md": "doc", ".rst": "doc", ".txt": "doc",
    ".yaml": "config", ".yml": "config", ".json": "config", ".toml": "config", ".cfg": "config", ".ini": "config",
    ".log": "log", ".xml": "junit",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".gif": "image", ".webp": "image",
    ".js": "text", ".ts": "text", ".css": "text", ".scss": "text", ".less": "text", ".sh": "text", ".sql": "text",
}
LOG_NAME = re.compile(r"(^|[\W_])(logs?|errors?|stderr|stdout)([\W_]|$)", re.I)
NAMES = {"Dockerfile": "config", "Makefile": "config", "Procfile": "config", "requirements.txt": "config",
         "setup.py": "python", "manage.py": "python", ".env.example": "config"}


@dataclass
class FileEntry:
    rel: str      # repo-relative POSIX path
    abs: Path
    category: str
    size: int


def classify(rel: str) -> str | None:
    name = rel.rsplit("/", 1)[-1]
    if name in NAMES:
        return NAMES[name]
    if name.lower().endswith(SKIP_SUFFIXES):
        return None
    cat = EXT.get(os.path.splitext(name)[1].lower())
    if cat == "doc" and "/templates/" in f"/{rel}":
        return "template"           # Django .txt email templates
    if cat == "doc" and name.lower().endswith(".txt") and (LOG_NAME.search(name.rsplit(".", 1)[0]) or "/logs/" in f"/{rel}"):
        return "log"
    return cat


def walk(root: Path, max_bytes: int = 1024 * 1024) -> tuple[list[FileEntry], list[dict]]:
    """Return (supported files, skipped/unsupported report)."""
    root = Path(root)
    files, skipped = [], []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")
                             and not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                skipped.append({"path": rel, "reason": "symlink"})
                continue
            cat = classify(rel)
            size = p.stat().st_size
            if cat is None:
                skipped.append({"path": rel, "reason": "unsupported"})
            elif size == 0:
                skipped.append({"path": rel, "reason": "empty"})
            elif size > max_bytes and cat != "image":
                skipped.append({"path": rel, "reason": "too_large"})
            elif cat != "image" and is_binary(p):
                skipped.append({"path": rel, "reason": "binary"})
            else:
                files.append(FileEntry(rel, p, cat, size))
    return files, skipped


def is_binary(path: Path) -> bool:
    with open(path, "rb") as fh:
        return b"\0" in fh.read(8192)


def read_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")
