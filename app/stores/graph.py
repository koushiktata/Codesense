"""Code graph: read and traverse the NetworkX graph the pipeline wrote to <workspace>/index/graph.json.

Node ids (written by the parsers / linker / pipeline):
  file:<path>  module:<mod>  symbol:<mod>.<Qual.name>  name:<Short>  call:<short>
  url:<namespace:name>  template:<name>  chunk:<chunk id>
Calls and URL routes are recorded by *name* (call:get_voucher_form, name:BasketView), so a
symbol and its short names are treated as one entity when traversing. Name-based hops are
marked ``by_name`` because two functions with the same short name cannot be told apart.

FR-2.1  module relationships (defines, imports, calls, inherits)
FR-3.3  graph traversal as a retrieval strategy
FR-3.5  dependency lookup tool
FR-4.1  cross-modal edges (image -> template/view, traceback -> code, doc -> code)
FR-5.1  feature flow: follow edges forward (url -> view -> form/template)
FR-5.2  change impact: follow dependency edges backwards (who calls/imports/routes to this?)
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import networkx as nx

from app.ingest.chunk import Chunk

# Edges that only say where something lives; they are not dependencies.
STRUCTURAL = frozenset({"defines", "contains", "is_template", "appears_in_trace"})
MAX_DEPTH = 5
MAX_EDGES = 200
MAX_NAME_MATCHES = 3  # resolve call:<name> to at most this many symbols, else it is too ambiguous


def kind_of(nid: str) -> str:
    return nid.split(":", 1)[0]


def short_name(nid: str) -> str:
    rest = nid.split(":", 1)[-1]
    return rest.rsplit(".", 1)[-1].rsplit("/", 1)[-1]


class CodeGraph:
    def __init__(self, graph: nx.DiGraph, chunks: Sequence[Chunk]) -> None:
        self.graph = graph
        self._chunks = {c.id: c for c in chunks}
        self._symbols_by_short: dict[str, list[str]] = defaultdict(list)
        for nid in graph.nodes:
            if kind_of(nid) == "symbol":
                self._symbols_by_short[short_name(nid)].append(nid)
        # symbol node -> chunks, for citations
        self._symbol_chunks: dict[str, list[Chunk]] = defaultdict(list)
        self._template_chunks: dict[str, list[Chunk]] = defaultdict(list)
        self._url_chunks: dict[str, list[Chunk]] = defaultdict(list)
        self._file_chunks: dict[str, list[Chunk]] = defaultdict(list)
        for c in chunks:
            self._file_chunks[c.path].append(c)
            module = c.metadata.get("module")
            if c.kind in ("function", "class") and module and c.symbol:
                self._symbol_chunks[f"symbol:{module}.{c.symbol}"].append(c)
            elif c.kind == "module" and c.symbol:
                self._symbol_chunks[f"module:{c.symbol}"].append(c)
            elif c.kind == "template" and c.metadata.get("template"):
                self._template_chunks[f"template:{c.metadata['template']}"].append(c)
            elif c.kind == "url_map":
                for route in c.metadata.get("routes", []):
                    if route.get("name"):
                        self._url_chunks[f"url:{route['name']}"].append(c)

    @classmethod
    def load(cls, path: Path, chunks: Sequence[Chunk]) -> CodeGraph:
        if not path.is_file():
            return cls(nx.DiGraph(), chunks)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(nx.node_link_graph(data, edges="links"), chunks)

    # ---- lookup ----

    def node(self, nid: str) -> dict[str, Any] | None:
        if nid not in self.graph:
            return None
        return {"id": nid, "kind": kind_of(nid), **self.graph.nodes[nid]}

    def find(self, name: str, kind: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Case-insensitive lookup: exact short name, then suffix, then substring.
        Defined symbols/urls/templates rank above bare name:/call: references."""
        needle = name.lower().strip()
        if not needle:
            return []
        ranked = []
        for nid in self.graph.nodes:
            k = kind_of(nid)
            if (kind and k != kind) or k == "chunk":
                continue
            full = nid.split(":", 1)[-1].lower()
            if short_name(nid).lower() == needle or full == needle:
                score = 0
            elif full.endswith(needle):
                score = 1
            elif needle in full:
                score = 2
            else:
                continue
            ranked.append((score, k in ("name", "call"), len(full), nid))
        ranked.sort()
        return [self.node(nid) for *_, nid in ranked[:limit]]

    # ---- traversal ----

    def neighbors(self, nid: str, relations: Iterable[str] | None = None,
                  direction: str = "out") -> list[dict[str, Any]]:
        wanted = set(relations) if relations else None
        return [{"source": s, "relation": r, "target": t, "by_name": b}
                for s, r, t, b in self._step(nid, wanted, direction)]

    def trace(self, nid: str, relations: Iterable[str] | None = None, direction: str = "out",
              max_depth: int = 3) -> list[dict[str, Any]]:
        """Breadth-first walk. direction="out" follows a feature flow (FR-5.1),
        direction="in" finds what depends on nid (FR-5.2). Returns edges ordered by depth."""
        if direction not in ("out", "in"):
            raise ValueError("direction must be 'out' or 'in'")
        if nid not in self.graph:
            return []
        wanted = set(relations) if relations else None
        limit = max(1, min(max_depth, MAX_DEPTH))
        seen, queue, edges = {nid}, deque([(nid, 0)]), []
        while queue and len(edges) < MAX_EDGES:
            current, depth = queue.popleft()
            if depth >= limit:
                continue
            for s, r, t, by_name in self._step(current, wanted, direction):
                edges.append({"source": s, "relation": r, "target": t, "depth": depth + 1, "by_name": by_name})
                nxt = t if direction == "out" else s
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, depth + 1))
        return edges[:MAX_EDGES]

    def flow(self, nid: str, max_depth: int = 4) -> list[dict[str, Any]]:
        """Feature flow from a URL, view or function (FR-5.1)."""
        return self.trace(nid, direction="out", max_depth=max_depth)

    def impact(self, nid: str, max_depth: int = 3) -> list[dict[str, Any]]:
        """Everything that may be affected if nid changes (FR-5.2)."""
        return self.trace(nid, direction="in", max_depth=max_depth)

    def _step(self, nid: str, wanted: set[str] | None, direction: str):
        """One hop, yielding (source, relation, target, by_name). Structural edges are skipped
        for impact; name aliases are bridged so calls/routes reach the defining symbol."""
        if nid not in self.graph:
            return
        if direction == "out":
            for _, t, data in self.graph.out_edges(nid, data=True):
                rel = data.get("relation", "")
                if wanted is None or rel in wanted:
                    yield nid, rel, t, False
            if kind_of(nid) == "call" and (wanted is None or "resolves_to" in wanted):
                candidates = self._symbols_by_short.get(short_name(nid), [])
                if 0 < len(candidates) <= MAX_NAME_MATCHES:
                    for sym in candidates:
                        yield nid, "resolves_to", sym, True
        else:
            for s, _, data in self.graph.in_edges(nid, data=True):
                rel = data.get("relation", "")
                if rel in STRUCTURAL or (wanted is not None and rel not in wanted):
                    continue
                yield s, rel, nid, False
            if kind_of(nid) == "symbol":  # callers / subclasses / routes refer to it by short name
                short = short_name(nid)
                for alias in (f"call:{short}", f"name:{short}"):
                    if alias in self.graph and alias != nid:
                        yield alias, "resolves_to", nid, True

    # ---- evidence ----

    def chunks_for(self, nid: str, limit: int = 5) -> list[Chunk]:
        """Chunks that cite a graph node (so graph answers carry path + line evidence, FR-3.6)."""
        k = kind_of(nid)
        rest = nid.split(":", 1)[-1]
        if k == "chunk":
            found = [self._chunks[rest]] if rest in self._chunks else []
        elif k in ("symbol", "module"):
            found = self._symbol_chunks.get(nid, [])
        elif k == "template":
            found = self._template_chunks.get(nid, [])
        elif k == "url":
            found = self._url_chunks.get(nid, [])
        elif k == "file":
            found = self._file_chunks.get(rest, [])
        elif k == "name":
            found = [c for _, sym in self.graph.out_edges(nid) for c in self._symbol_chunks.get(sym, [])]
        elif k == "call":
            found = [c for sym in self._symbols_by_short.get(rest, [])[:MAX_NAME_MATCHES]
                     for c in self._symbol_chunks.get(sym, [])]
        else:
            found = []
        return list(found)[:limit]
