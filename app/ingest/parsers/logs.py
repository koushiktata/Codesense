"""Logs (Python tracebacks, error lines) and JUnit XML test results."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from app.ingest.chunk import Chunk, window_chunks

FRAME_RE = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
EXC_RE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)|AssertionError)\b:?\s*(.*)")
ERROR_RE = re.compile(r"\b(ERROR|CRITICAL|FATAL|Exception|Traceback)\b")


def frames(text: str) -> list[dict]:
    return [{"file": f.replace("\\", "/"), "line": int(n), "func": fn} for f, n, fn in FRAME_RE.findall(text)]


def parse_log(path: str, text: str) -> list[Chunk]:
    lines = text.splitlines()
    chunks, covered, i = [], set(), 0
    while i < len(lines):
        if lines[i].lstrip().startswith("Traceback (most recent call last)"):
            j = i + 1
            while j < len(lines) and (lines[j].startswith((" ", "\t")) or not lines[j].strip()):
                j += 1
            end = min(j, len(lines) - 1)  # include the exception line
            if i > 0 and i - 1 not in covered and ERROR_RE.search(lines[i - 1]):
                i -= 1  # keep the log line that introduced the traceback (request, logger)
            body = "\n".join(lines[i:end + 1])
            m = EXC_RE.match(lines[end].strip()) if end < len(lines) else None
            meta = {"frames": frames(body), "exception": m.group(1) if m else None,
                    "message": (m.group(2) if m else lines[end].strip())[:300]}
            chunks.append(Chunk(path, i + 1, end + 1, "traceback", "log", body,
                                meta["exception"], None, meta))
            covered.update(range(i, end + 1))
            i = end + 1
        else:
            i += 1
    # Error lines outside tracebacks, with a little context.
    for n, line in enumerate(lines):
        if n not in covered and ERROR_RE.search(line):
            a, b = max(0, n - 2), min(len(lines), n + 3)
            if any(k in covered for k in range(a, b)):
                continue
            chunks.append(Chunk(path, a + 1, b, "log", "log", "\n".join(lines[a:b]), None, None,
                                {"frames": frames("\n".join(lines[a:b]))}))
            covered.update(range(a, b))
    if not chunks:
        chunks = window_chunks(path, text, "log", "log", size=80, overlap=0)
    return chunks


def parse_junit(path: str, text: str) -> list[Chunk] | None:
    """Return test-result chunks, or None if this XML is not a JUnit report."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return None
    if root.tag not in {"testsuites", "testsuite"}:
        return None
    chunks, total, failed = [], 0, 0
    for case in root.iter("testcase"):
        total += 1
        problem = next((c for c in case if c.tag in {"failure", "error"}), None)
        if problem is None:
            continue
        failed += 1
        name = f"{case.get('classname', '')}.{case.get('name', '')}".strip(".")
        detail = (problem.get("message") or "") + "\n" + (problem.text or "")
        meta = {"status": problem.tag, "classname": case.get("classname"), "test": case.get("name"),
                "file": case.get("file"), "frames": frames(detail), "message": (problem.get("message") or "")[:300]}
        chunks.append(Chunk(path, 1, len(text.splitlines()), "test_case", "test",
                            f"{problem.tag.upper()}: {name}\n{detail.strip()[:3000]}", name, None, meta))
    summary = f"JUnit report: {total} tests, {failed} failed/errored"
    chunks.insert(0, Chunk(path, 1, len(text.splitlines()), "test_summary", "test", summary, None, None,
                           {"tests": total, "failed": failed}))
    return chunks
