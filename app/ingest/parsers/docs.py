"""Docs (Markdown, reStructuredText, text) split by heading; config files (YAML/JSON/TOML/INI) validated + windowed."""

from __future__ import annotations

import json
import re
import tomllib

import yaml

from app.ingest.chunk import Chunk, window_chunks

MD_HEADING = re.compile(r"^(#{1,6})\s+(.+)")
RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
INLINE_CODE = re.compile(r"``?([A-Za-z_][\w.]{2,80})``?")


def _sections(lines: list[str], rst: bool) -> list[tuple[int, str]]:
    """Return (0-based line index, title) of each heading."""
    heads = []
    for i, line in enumerate(lines):
        if not rst and (m := MD_HEADING.match(line)):
            heads.append((i, m.group(2).strip()))
        elif rst and i > 0 and RST_UNDERLINE.match(line) and lines[i - 1].strip() and len(line.strip()) >= len(lines[i - 1].strip()):
            heads.append((i - 1, lines[i - 1].strip()))
    return heads


def parse_doc(path: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    heads = _sections(lines, path.lower().endswith(".rst"))
    if not heads or heads[0][0] != 0:
        heads.insert(0, (0, path.rsplit("/", 1)[-1]))
    chunks = []
    for n, (start, title) in enumerate(heads):
        end = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        body = "\n".join(lines[start:end])
        if not body.strip():
            continue
        meta = {"section": title, "mentions": sorted(set(INLINE_CODE.findall(body)))[:30]}
        if end - start > 80:
            chunks += window_chunks(path, body, "doc_section", "doc", start=start + 1, size=80, overlap=10,
                                    symbol=title, metadata=meta)
        else:
            chunks.append(Chunk(path, start + 1, end, "doc_section", "doc", body, title, None, meta))
    return chunks


def parse_config(path: str, text: str) -> list[Chunk]:
    ext = path.rsplit(".", 1)[-1].lower()
    meta: dict = {}
    try:
        data = (json.loads(text) if ext == "json" else tomllib.loads(text) if ext == "toml"
                else yaml.safe_load(text) if ext in {"yaml", "yml"} else None)
        if isinstance(data, dict):
            meta["keys"] = list(data)[:40]
    except Exception as exc:  # invalid config is still indexed, flagged
        meta["parse_error"] = str(exc)[:200]
    return window_chunks(path, text, "config", "config", language=ext, size=80, overlap=10, metadata=meta)
