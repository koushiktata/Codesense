"""Ingestion pipeline: Fetch -> Walk -> Parsers -> Chunks -> Linker -> Embedder -> persisted index.

Run as a background task. Progress is reported through ``on_status(stage, info)`` (the API layer
writes it to SQLite) and to ``<workspace>/index/status.json``. Repository code is only read and
parsed (ast / regex / yaml.safe_load); it is never imported or executed.

Index layout (``<workspace>/index/``): chunks.jsonl, embeddings.npy (row i = chunk i),
graph.json (NetworkX node-link), manifest.json, chroma/ (ChromaDB collection ``repo_<repo_id>``).
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Callable

import networkx as nx
import numpy as np

from app.config import get_settings
from app.ingest import fetch
from app.ingest.chunk import Chunk
from app.ingest.embedder import get_embedder, write_chroma
from app.ingest.linker import link
from app.ingest.parsers.code import parse_python, parse_text_code
from app.ingest.parsers.django_parser import parse_django, parse_template
from app.ingest.parsers.docs import parse_config, parse_doc
from app.ingest.parsers.logs import parse_junit, parse_log
from app.ingest.parsers.vision import parse_image
from app.ingest.walker import FileEntry, read_text, walk
from app.stores.workspace import Workspace, WorkspaceManager

StatusFn = Callable[[str, dict], None]
IMAGE_HINTS = ("screenshot", "screen", "docs/", "images/", "ui", "page")


def parse_file(f: FileEntry, edges: list, use_vision: bool = False) -> list[Chunk]:
    if f.category == "image":
        return [parse_image(f.rel, f.abs, use_model=use_vision)]
    text = read_text(f.abs)
    if f.category == "python":
        chunks, e, tree = parse_python(f.rel, text)
        edges += e
        if tree is not None:
            dj_chunks, dj_edges = parse_django(f.rel, tree)
            chunks += dj_chunks
            edges += dj_edges
        return chunks
    if f.category == "template":
        chunks, e = parse_template(f.rel, text)
        edges += e
        return chunks
    if f.category == "doc":
        return parse_doc(f.rel, text)
    if f.category == "config":
        return parse_config(f.rel, text)
    if f.category == "log":
        return parse_log(f.rel, text)
    if f.category == "junit":
        return parse_junit(f.rel, text) or parse_config(f.rel, text)
    return parse_text_code(f.rel, text)


def _vision_order(f: FileEntry) -> tuple:
    rel = f.rel.lower()
    return (rel.startswith("images/"), any(h in rel for h in IMAGE_HINTS), -f.size)


def build_index(root: Path, index_dir: Path, repo_id: str, *, extra_roots: dict[str, Path] | None = None,
                status: StatusFn = lambda s, i: None, embedder=None) -> dict:
    s = get_settings()
    files, skipped = walk(root, max_bytes=s.max_parse_kb * 1024)
    for prefix, extra in (extra_roots or {}).items():  # e.g. uploaded screenshots under "images/"
        if extra.is_dir():
            more, sk = walk(extra, max_bytes=s.max_parse_kb * 1024)
            files += [FileEntry(f"{prefix}/{f.rel}", f.abs, f.category, f.size) for f in more]
            skipped += sk
    status("parsing", {"files": len(files)})

    images = sorted((f for f in files if f.category == "image"), key=_vision_order, reverse=True)
    vision_set = {f.rel for f in images[: s.max_vision_images]}
    chunks: list[Chunk] = []
    edges: list = []
    errors = []
    by_category: dict[str, int] = {}
    for n, f in enumerate(files, 1):
        by_category[f.category] = by_category.get(f.category, 0) + 1
        try:
            chunks += parse_file(f, edges, use_vision=f.rel in vision_set)
        except Exception as exc:  # one bad file must not abort the ingest
            errors.append({"path": f.rel, "error": f"{type(exc).__name__}: {exc}"[:300]})
        if n % 500 == 0:
            status("parsing", {"files": len(files), "parsed": n})

    unique: dict[str, Chunk] = {}
    for c in chunks:
        while c.id in unique:  # extremely rare collision: keep both
            c.id = c.id + "x"
        unique[c.id] = c
    chunks = list(unique.values())

    status("linking", {"chunks": len(chunks)})
    edges += link(chunks, edges)

    status("embedding", {"chunks": len(chunks)})
    emb = embedder or get_embedder()
    vectors = emb.encode([c.embed_text() for c in chunks]) if chunks else np.zeros((0, 384), np.float32)

    status("indexing", {"chunks": len(chunks)})
    index_dir.mkdir(parents=True, exist_ok=True)
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    np.save(index_dir / "embeddings.npy", vectors)

    graph = nx.DiGraph()
    for c in chunks:
        graph.add_node(f"chunk:{c.id}", path=c.path, kind=c.kind)
        graph.add_edge(f"file:{c.path}", f"chunk:{c.id}", relation="contains")
    for src, dst, rel in edges:
        graph.add_edge(src, dst, relation=rel)
    (index_dir / "graph.json").write_text(json.dumps(nx.node_link_data(graph, edges="links")), encoding="utf-8")
    chroma_ok = False
    try:
        chroma_ok = write_chroma(index_dir, repo_id, chunks, vectors)
    except Exception as exc:
        errors.append({"path": "<chroma>", "error": str(exc)[:300]})

    kinds: dict[str, int] = {}
    for c in chunks:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    return {
        "files_indexed": len(files), "files_by_category": by_category, "skipped": skipped[:500],
        "skipped_count": len(skipped), "parse_errors": errors, "chunks": len(chunks), "chunks_by_kind": kinds,
        "graph_nodes": graph.number_of_nodes(), "graph_edges": graph.number_of_edges(),
        "cross_modal_links": sum(1 for _, _, r in edges if r in {"depicts", "depicts_view", "trace_frame", "mentions"}),
        "embedding_model": getattr(emb, "name", "unknown"), "chroma": chroma_ok,
    }


def ingest(repo_id: str, *, url: str | None = None, zip_path: Path | None = None, ref: str | None = None,
           manager: WorkspaceManager | None = None, on_status: StatusFn | None = None, embedder=None) -> dict:
    """Fetch and index a repository into its workspace. Returns the manifest (status 'completed' or 'failed')."""
    manager = manager or WorkspaceManager()
    ws: Workspace = manager.get_or_create(repo_id)
    index_dir = ws.path / "index"
    started = time.time()

    def status(stage: str, info: dict | None = None):
        record = {"repo_id": repo_id, "status": stage, **(info or {}), "updated": time.time()}
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / "status.json").write_text(json.dumps(record), encoding="utf-8")
        if on_status:
            on_status(stage, record)

    manifest: dict = {"repo_id": repo_id}
    try:
        if bool(url) == bool(zip_path):
            raise fetch.FetchError("Provide exactly one of a GitHub URL or a ZIP file")
        status("fetching")
        result = fetch.fetch_github(ws, url, ref=ref) if url else fetch.fetch_zip(ws, Path(zip_path))
        manifest["source"] = result.to_dict()
        manifest.update(build_index(result.path, index_dir, repo_id, extra_roots={"images": ws.images_dir},
                                    status=status, embedder=embedder))
        manifest["source_root"] = result.path.relative_to(ws.path).as_posix()
        manifest["status"] = "completed"
    except fetch.FetchError as exc:
        manifest.update(status="failed", error=str(exc))
    except Exception as exc:
        manifest.update(status="failed", error=f"Internal ingestion error: {type(exc).__name__}: {exc}",
                        trace=traceback.format_exc()[-2000:])
    manifest["duration_s"] = round(time.time() - started, 2)
    index_dir.mkdir(parents=True, exist_ok=True)
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    status(manifest["status"], {k: manifest[k] for k in ("chunks", "error") if k in manifest})
    return manifest


def load_index(ws: Workspace) -> tuple[list[Chunk], np.ndarray, nx.DiGraph]:
    """Read a persisted index (for retrieval / agent tools)."""
    d = ws.path / "index"
    with open(d / "chunks.jsonl", encoding="utf-8") as fh:
        chunks = [Chunk.from_dict(json.loads(line)) for line in fh]
    graph = nx.node_link_graph(json.loads((d / "graph.json").read_text(encoding="utf-8")), edges="links")
    return chunks, np.load(d / "embeddings.npy"), graph


_PROGRESS = {"fetching": 0.05, "parsing": 0.2, "linking": 0.6, "embedding": 0.7, "indexing": 0.9}


def run_pipeline(repo_id: str, source_type: str, source: str, workspace_dir: Path, report) -> dict:
    """Entry point used by app.services: report(stage, progress, message); raises on failure."""
    def on_status(stage: str, info: dict):
        if stage in _PROGRESS:
            detail = ", ".join(f"{k}={info[k]}" for k in ("files", "parsed", "chunks") if k in info)
            report(stage, _PROGRESS[stage], detail or None)

    manager = WorkspaceManager(Path(workspace_dir).parent)
    kwargs = {"url": source} if source_type == "git" else {"zip_path": Path(source)}
    manifest = ingest(repo_id, manager=manager, on_status=on_status, **kwargs)
    if manifest["status"] != "completed":
        raise RuntimeError(manifest.get("error", "Ingestion failed"))
    src = manifest.get("source", {})
    return {"branch": src.get("branch"), "commit": src.get("commit"), "files": manifest["files_indexed"],
            "chunks": manifest["chunks"], "graph_edges": manifest["graph_edges"],
            "cross_modal_links": manifest["cross_modal_links"], "embedding_model": manifest["embedding_model"],
            "skipped": manifest["skipped_count"], "parse_errors": len(manifest["parse_errors"])}
