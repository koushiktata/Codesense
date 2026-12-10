# ToolNode tools: hybrid search (Chroma + BM25), graph traversal, file read,
# image lookup, static scan (bandit, ruff; read-only, never executes repo code).
"""Read-only investigation tools bound to one repository's index.

Every tool is a closure over a single :class:`app.stores.RepoIndex`, so the
model can never choose another ``repo_id``: repository isolation does not
depend on the LLM. Tools return ``(content, artifact)``: ``content`` is the
text the model sees (repository text wrapped as untrusted), ``artifact`` is a
structured record the graph stores in ``ProviderState``.

Only tools allowed by the Router are built, and the LangGraph ``ToolNode``
refuses any other name.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from app.agent.contracts import (
    GraphEdge,
    GraphNode,
    GraphResult,
    Modality,
    RetrievedChunk,
    ToolName,
)
from app.agent.prompts import wrap_untrusted
from app.agent.state import StaticFinding

__all__ = ["MAX_TEXT_CHARS", "build_tools", "chunk_to_record", "run_static_scan"]

MAX_TEXT_CHARS = 1500          # per chunk shown to the model
MAX_K = 12
SCAN_TIMEOUT_SECONDS = 90
MAX_FINDINGS = 60


def chunk_to_record(chunk: Any, score: float, source: str) -> RetrievedChunk:
    """Convert a store ``Chunk`` into the agent's ``RetrievedChunk`` record."""
    try:
        modality = Modality(chunk.modality)
    except ValueError:
        modality = Modality.DOC
    return RetrievedChunk(
        chunk_id=chunk.id, path=chunk.path, start_line=max(1, chunk.start_line),
        end_line=max(chunk.start_line, chunk.end_line, 1), kind=chunk.kind, modality=modality,
        text=chunk.text, score=float(score), source=source if source in ("vector", "bm25") else "hybrid",
        metadata={"symbol": chunk.symbol} if chunk.symbol else {},
    )


def _format_chunks(records: Sequence[RetrievedChunk]) -> str:
    if not records:
        return "No results."
    out = []
    for r in records:
        label = f"[{r.path}:{r.start_line}-{r.end_line}] {r.kind}" + (
            f" {r.metadata['symbol']}" if r.metadata.get("symbol") else "")
        out.append(f"{label}\n{wrap_untrusted(r.text[:MAX_TEXT_CHARS], f'{r.path}:{r.start_line}-{r.end_line}')}")
    return "\n\n".join(out)


def _clamp_k(k: int) -> int:
    return max(1, min(int(k), MAX_K))


def _modality_filter(modality: str | None) -> dict[str, Any] | None:
    if not modality:
        return None
    Modality(modality)  # raises ValueError for unknown values
    return {"modality": modality}


# --------------------------------------------------------------------------- #
# Static scan (read-only)
# --------------------------------------------------------------------------- #
def _scanner(module: str) -> list[str]:
    exe = shutil.which(module, path=str(Path(sys.executable).parent)) or shutil.which(module)
    return [exe] if exe else [sys.executable, "-m", module]


def _clean_env() -> dict[str, str]:
    """Minimal environment for scanners: no API keys or other secrets."""
    return {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")}


def _rel(path: str, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).name


# Short, generic remediation advice for the most common Bandit checks; other
# findings point to the scanner's own documentation.
_BANDIT_FIXES = {
    "B101": "Do not rely on assert for runtime checks; raise an explicit exception.",
    "B102": "Avoid exec(); use explicit dispatch or a safe parser.",
    "B105": "Load secrets from the environment or a secret manager, not source code.",
    "B106": "Load secrets from the environment or a secret manager, not source code.",
    "B107": "Load secrets from the environment or a secret manager, not source code.",
    "B108": "Use tempfile.mkstemp()/TemporaryDirectory() instead of fixed /tmp paths.",
    "B110": "Log or handle the exception instead of silently passing.",
    "B201": "Never run Flask with debug=True in production.",
    "B301": "Do not unpickle untrusted data; use JSON or a safe format.",
    "B303": "Use a strong hash (SHA-256 or better); use bcrypt/argon2 for passwords.",
    "B307": "Replace eval() with ast.literal_eval() or explicit parsing.",
    "B311": "Use the secrets module for security-sensitive randomness.",
    "B324": "Use a strong hash (SHA-256 or better); use bcrypt/argon2 for passwords.",
    "B501": "Keep TLS certificate verification enabled (verify=True).",
    "B506": "Use yaml.safe_load() instead of yaml.load().",
    "B602": "Avoid shell=True; pass an argument list to subprocess.",
    "B605": "Avoid os.system(); use subprocess with an argument list.",
    "B608": "Use parameterised queries instead of string-built SQL.",
}
# Ruff rule prefixes that usually indicate a real defect rather than style.
_RUFF_MEDIUM = ("F", "E9", "B", "S", "PLE")


def _ruff_finding(item: dict[str, Any], root: Path) -> StaticFinding:
    loc, end = item.get("location") or {}, item.get("end_location") or {}
    code = str(item.get("code") or "ruff")
    fix = (item.get("fix") or {}).get("message")
    url = item.get("url")
    return StaticFinding(
        tool="ruff", rule_id=code, message=str(item.get("message", ""))[:300],
        path=_rel(item.get("filename", ""), root),
        start_line=max(1, int(loc.get("row") or 1)),
        end_line=max(1, int(end.get("row") or loc.get("row") or 1)),
        severity="medium" if code.startswith(_RUFF_MEDIUM) else "low",
        remediation=(fix or (f"See {url}" if url else "Review the flagged code."))[:300])


def _bandit_finding(item: dict[str, Any], root: Path) -> StaticFinding:
    lines = item.get("line_range") or [item.get("line_number") or 1]
    test_id = str(item.get("test_id", "bandit"))
    info = item.get("more_info")
    return StaticFinding(
        tool="bandit", rule_id=test_id, message=str(item.get("issue_text", ""))[:300],
        path=_rel(item.get("filename", ""), root),
        start_line=max(1, int(lines[0])), end_line=max(1, int(lines[-1])),
        severity=str(item.get("issue_severity", "")).lower() or None,
        remediation=(_BANDIT_FIXES.get(test_id) or (f"See {info}" if info else "Review the flagged code."))[:300])


def run_static_scan(source_root: Path, target: Path) -> tuple[list[StaticFinding], list[str]]:
    """Run Bandit and Ruff read-only on ``target`` (inside ``source_root``).

    * Ruff: ``--isolated`` ignores the repository's own config, ``--no-cache``
      writes no ``.ruff_cache``, ``--no-fix`` never edits files.
    * Bandit: an empty profile from a temp file, so repository config is not used.
    * Both run with a minimal environment, no shell, a timeout, and a cwd
      outside the repository. Repository code is never imported or executed.

    Returns findings (most severe first) and scanner errors; a missing or
    crashing scanner is reported as an error, never as "no findings".
    """
    findings: list[StaticFinding] = []
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="codesense-scan-") as tmp:
        profile = Path(tmp) / "bandit.yaml"
        profile.write_text("{}\n", encoding="utf-8")
        jobs = {
            "ruff": _scanner("ruff") + ["check", "--isolated", "--no-cache", "--no-fix", "--exit-zero",
                                        "--output-format", "json", str(target)],
            "bandit": _scanner("bandit") + ["-r", "-f", "json", "-q", "-c", str(profile), str(target)],
        }
        for tool, cmd in jobs.items():
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=SCAN_TIMEOUT_SECONDS,
                                      cwd=tmp, env=_clean_env(), check=False, shell=False)
                if not proc.stdout.strip():
                    # Both scanners always print JSON when they run; no output
                    # means the scanner is missing or crashed.
                    errors.append(f"{tool}: unavailable or failed (exit {proc.returncode})")
                    continue
                data = json.loads(proc.stdout)
            except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError) as exc:
                errors.append(f"{tool}: {type(exc).__name__}")
                continue
            if tool == "ruff":
                findings += [_ruff_finding(i, source_root) for i in data if isinstance(i, dict)]
            else:
                findings += [_bandit_finding(i, source_root) for i in data.get("results", [])]
    order = {"high": 0, "medium": 1, "low": 2, None: 3}
    findings.sort(key=lambda f: (order.get(f.severity, 3), f.path, f.start_line))
    return findings[:MAX_FINDINGS], errors


# --------------------------------------------------------------------------- #
# Tool factory
# --------------------------------------------------------------------------- #
def build_tools(index: Any, allowed: Sequence[str | ToolName]) -> list[BaseTool]:
    """Build the allowed tools for one repository index (``app.stores.RepoIndex``)."""
    ws = index.workspace

    def semantic_search(query: str, k: int = 8, modality: str | None = None) -> tuple[str, dict]:
        """Hybrid semantic + keyword search (ChromaDB vectors fused with BM25). Optional modality: code, doc, config, log, test, image."""
        hits = index.hybrid_search(query, k=_clamp_k(k), filters=_modality_filter(modality))
        recs = [chunk_to_record(h.chunk, h.score, h.retriever) for h in hits]
        return _format_chunks(recs), {"chunks": recs}

    def keyword_search(query: str, k: int = 8, modality: str | None = None) -> tuple[str, dict]:
        """Exact keyword / identifier search (BM25). Best for names, error messages and settings."""
        hits = index.bm25.search(query, k=_clamp_k(k), filters=_modality_filter(modality))
        recs = [chunk_to_record(h.chunk, h.score, "bm25") for h in hits]
        return _format_chunks(recs), {"chunks": recs}

    def graph_traverse(name: str, direction: str = "out", max_depth: int = 2) -> tuple[str, dict]:
        """Follow the code graph from a symbol, URL name, template or file. direction='out' follows calls/flow (URL -> view -> template); 'in' finds callers/dependents (impact)."""
        if direction not in ("out", "in"):
            return "direction must be 'out' or 'in'", {}
        matches = index.graph.find(name, limit=3)
        if not matches:
            return f"No graph node matches {name!r}.", {}
        root = matches[0]["id"]
        edges = index.graph.trace(root, direction=direction, max_depth=max(1, min(int(max_depth), 4)))[:40]
        node_ids = {root} | {e["source"] for e in edges} | {e["target"] for e in edges}
        evidence = []
        for nid in list(node_ids)[:15]:
            for c in index.graph.chunks_for(nid, limit=1):
                evidence.append(chunk_to_record(c, 0.0, "hybrid"))
        lines = [f"Root: {root} (other matches: {[m['id'] for m in matches[1:]]})"]
        lines += [f"{e['source']} -{e['relation']}-> {e['target']}" + (" (by name)" if e.get("by_name") else "")
                  for e in edges] or ["(no edges)"]
        result = GraphResult(
            root_ids=(root,),
            nodes=tuple(GraphNode(node_id=n, kind=n.split(":", 1)[0], name=n.split(":", 1)[-1])
                        for n in sorted(node_ids)),
            edges=tuple(GraphEdge(source=e["source"], target=e["target"], relation=e["relation"])
                        for e in edges),
        )
        text = "\n".join(lines) + "\n\nEvidence:\n" + _format_chunks(evidence[:8])
        return text, {"graph": result, "chunks": evidence[:8]}

    def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> tuple[str, dict]:
        """Read a repository file by repo-relative path and 1-based inclusive line range (max 400 lines). Read before you cite."""
        rows = ws.read_lines(path, int(start_line), int(end_line) if end_line else None)
        if not rows:
            return f"{path}: no lines in range {start_line}-{end_line}", {}
        body = "\n".join(f"{n:>5}: {t}" for n, t in rows)
        rec = RetrievedChunk(chunk_id=f"read:{path}:{rows[0][0]}-{rows[-1][0]}", path=path,
                             start_line=rows[0][0], end_line=rows[-1][0], kind="file_read",
                             modality=Modality.CODE, text="\n".join(t for _, t in rows), score=1.0,
                             source="hybrid")
        total = ws.line_count(path)
        header = f"[{path}:{rows[0][0]}-{rows[-1][0]}] (file has {total} lines)"
        return f"{header}\n{wrap_untrusted(body, path)}", {"chunks": [rec]}

    def find_images(query: str, k: int = 3) -> tuple[str, dict]:
        """Find UI screenshots/diagrams relevant to the query and the views/templates linked to them."""
        hits = index.hybrid_search(query, k=_clamp_k(k), filters={"modality": "image"})
        recs, parts = [], []
        for h in hits:
            rec = chunk_to_record(h.chunk, h.score, "hybrid")
            recs.append(rec)
            links = [f"{rel} -> [{t.path}:{t.start_line}-{t.end_line}]" for rel, t in index.linked(h.chunk)][:5]
            parts.append(f"[{rec.path}:1-1] image\n{wrap_untrusted(rec.text[:MAX_TEXT_CHARS], rec.path)}"
                         + ("\nLinked: " + "; ".join(links) if links else ""))
        return ("\n\n".join(parts) or "No images found."), {"chunks": recs, "images": [r.path for r in recs]}

    def static_scan(path: str | None = None) -> tuple[str, dict]:
        """Run Bandit (security) and Ruff (quality) read-only on a file or folder (default: whole repository)."""
        root = ws.source_root()
        target = ws.resolve_source(path) if path else root
        if not target.exists():
            return f"Path not found: {path}", {}
        findings, errors = run_static_scan(root, target)
        lines = [f"[{f.path}:{f.start_line}-{f.end_line or f.start_line}] {f.tool} {f.rule_id}"
                 f"{' ' + f.severity if f.severity else ''}: {f.message}"
                 f"{' | fix: ' + f.remediation if f.remediation else ''}" for f in findings]
        text = "\n".join(lines) or "No findings."
        if errors:
            text += "\nScanner errors: " + ", ".join(errors)
        return wrap_untrusted(text, "static_scan"), {"findings": findings}

    impls = {
        ToolName.SEMANTIC_SEARCH: semantic_search, ToolName.KEYWORD_SEARCH: keyword_search,
        ToolName.GRAPH_TRAVERSE: graph_traverse, ToolName.READ_FILE: read_file,
        ToolName.FIND_IMAGES: find_images, ToolName.STATIC_SCAN: static_scan,
    }
    allowed_names = [ToolName(t) for t in allowed]
    return [StructuredTool.from_function(impls[name], name=name.value,
                                         response_format="content_and_artifact")
            for name in ToolName if name in allowed_names]
