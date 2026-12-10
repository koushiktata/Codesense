"""Cross-modal linker.

* image -> template (UI text overlap) -> view (via the Django "renders" edges)
* traceback / failing test frame -> code chunk containing that file + line
* doc section -> code symbol mentioned in inline code
Links are added both as graph edges and to chunk.metadata["links"] for retrieval.
"""

from __future__ import annotations

import re
from collections import defaultdict

from app.ingest.chunk import Chunk
from app.ingest.parsers.code import Edge

WORD = re.compile(r"[a-z][a-z0-9]{2,}")
STOP = {"the", "and", "for", "you", "your", "with", "this", "that", "from", "are", "has", "have", "not",
        "all", "can", "will", "png", "jpg", "jpeg", "screenshot", "image", "page", "html", "oscar"}


def _tokens(texts) -> set[str]:
    return {w for t in texts for w in WORD.findall(str(t).lower()) if w not in STOP}


def _add_link(chunk: Chunk, target: str, relation: str, score: float | None = None):
    links = chunk.metadata.setdefault("links", [])
    if not any(link["target"] == target and link["relation"] == relation for link in links):
        links.append({"target": target, "relation": relation, **({"score": round(score, 3)} if score else {})})


def link(chunks: list[Chunk], edges: list[Edge], top_k: int = 3, min_score: float = 0.15) -> list[Edge]:
    new: list[Edge] = []
    renders = defaultdict(set)  # template node -> view symbol nodes
    for src, dst, rel in edges:
        if rel == "renders":
            renders[dst].add(src)

    # image -> template -> view
    templates = [c for c in chunks if c.kind == "template"]
    tmpl_tokens = [(c, _tokens(c.metadata.get("ui_terms", []) + [c.metadata.get("template", "")])) for c in templates]
    for img in (c for c in chunks if c.modality == "image"):
        q = _tokens(img.metadata.get("ui_terms", []) + [img.metadata.get("description", ""), img.metadata.get("page", "")])
        if not q:
            continue
        scored = []
        for c, toks in tmpl_tokens:
            if toks and (common := q & toks):
                scored.append((len(common) / (len(q) * len(toks)) ** 0.5, c))  # set cosine
        best: dict[str, tuple[float, Chunk]] = {}
        for score, c in sorted(scored, key=lambda x: -x[0]):
            if score >= min_score and c.metadata["template"] not in best:
                best[c.metadata["template"]] = (score, c)
            if len(best) >= top_k:
                break
        for name, (score, c) in best.items():
            node = f"template:{name}"
            new.append((f"chunk:{img.id}", node, "depicts"))
            _add_link(img, c.id, "depicts_template", score)
            _add_link(c, img.id, "shown_in_image", score)
            for view in renders.get(node, ()):
                new.append((f"chunk:{img.id}", view, "depicts_view"))
                _add_link(img, view, "depicts_view", score)

    # traceback / test frame -> code
    by_path = defaultdict(list)
    for c in chunks:
        if c.modality == "code":
            by_path[c.path].append(c)
    paths = list(by_path)

    def resolve(file: str) -> str | None:
        file = file.lstrip("./")
        if file in by_path:
            return file
        matches = [p for p in paths if file.endswith("/" + p) or p.endswith("/" + file) or file.endswith(p)]
        return max(matches, key=len) if matches else None

    for c in chunks:
        for fr in c.metadata.get("frames", []):
            p = resolve(fr["file"])
            if not p:
                continue
            hits = [k for k in by_path[p] if k.start_line <= fr["line"] <= k.end_line]
            target = min(hits, key=lambda k: k.end_line - k.start_line) if hits else None
            new.append((f"chunk:{c.id}", f"file:{p}", "trace_frame"))
            if target:
                _add_link(c, target.id, "trace_frame")
                _add_link(target, c.id, "appears_in_trace")

    # doc -> code symbols
    symbols = defaultdict(list)
    for c in chunks:
        if c.modality == "code" and c.symbol and c.kind in {"class", "function"}:
            symbols[c.symbol.split(".")[-1]].append(c)
    for c in chunks:
        for m in c.metadata.get("mentions", []):
            for target in symbols.get(m.split(".")[-1], [])[:3]:
                _add_link(c, target.id, "mentions")
                new.append((f"chunk:{c.id}", f"symbol:{target.metadata.get('module')}.{target.symbol}", "mentions"))
    return new
