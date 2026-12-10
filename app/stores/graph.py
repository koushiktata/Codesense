"""Code graph (NetworkX), one per repo_id: structural relationships between code and artefacts.

Parsers add nodes and edges using the KIND_* and REL_* vocabulary below. The agent
traverses it for graph-based retrieval.

FR-2.1  module relationships: functions, classes, imports, calls
FR-3.3  graph traversal as a retrieval strategy
FR-3.5  dependency lookup tool
FR-4.1  cross-modal edges (UI element / diagram -> view / template)
FR-5.1  feature flow: follow outgoing edges (url -> view -> form/template)
FR-5.2  change impact: follow incoming edges (who calls/imports/uses this?)
FR-8.4  one graph file per repo_id

Node ids are "<kind>:<name>", e.g. "function:app.views.ProductDetailView.get",
"template:templates/catalogue/detail.html", "ui:screenshot.png#add-to-basket".
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable
from typing import Any

import networkx as nx

from app.stores.workspace import Workspace

# Node kinds
KIND_MODULE = "module"
KIND_CLASS = "class"
KIND_FUNCTION = "function"
KIND_URL = "url"
KIND_VIEW = "view"
KIND_FORM = "form"
KIND_TEMPLATE = "template"
KIND_UI = "ui"          # UI element extracted from a screenshot/diagram
KIND_IMAGE = "image"

# Edge relations (direction: source -> target)
REL_DEFINES = "defines"        # module -> class/function, class -> method
REL_IMPORTS = "imports"        # module -> module
REL_CALLS = "calls"            # function -> function
REL_INHERITS = "inherits"      # class -> base class
REL_ROUTES_TO = "routes_to"    # url -> view
REL_USES_FORM = "uses_form"    # view -> form
REL_RENDERS = "renders"        # view -> template
REL_CONTAINS = "contains"      # image -> ui element
REL_DEPICTS = "depicts"        # ui element -> view/template (cross-modal link)

# Relations meaning "source depends on target"; reversed, they give change impact (FR-5.2).
DEPENDENCY_RELATIONS = (REL_IMPORTS, REL_CALLS, REL_INHERITS, REL_ROUTES_TO, REL_USES_FORM, REL_RENDERS)

MAX_DEPTH = 5
MAX_RESULTS = 200


def node_id(kind: str, name: str) -> str:
    return f"{kind}:{name}"


class CodeGraph:
    def __init__(self, workspace: Workspace) -> None:
        self._file = workspace.index_dir / "graph.json"
        self.graph = nx.MultiDiGraph()

    # ---- building (used by parsers / linker) ----

    def add_node(self, kind: str, name: str, **attrs: Any) -> str:
        """Add or update a node. Useful attrs: path, start_line, end_line (for citations)."""
        nid = node_id(kind, name)
        if nid in self.graph:
            self.graph.nodes[nid].update(attrs)
        else:
            self.graph.add_node(nid, kind=kind, name=name, **attrs)
        return nid

    def add_edge(self, source: str, target: str, relation: str, **attrs: Any) -> None:
        """Add a typed edge. Unknown endpoints are created as placeholder nodes so that
        unresolved references (e.g. calls into third-party code) still appear in traversal."""
        for nid in (source, target):
            if nid not in self.graph:
                kind, _, name = nid.partition(":")
                self.graph.add_node(nid, kind=kind, name=name, external=True)
        if not self.graph.has_edge(source, target, key=relation):
            self.graph.add_edge(source, target, key=relation, relation=relation, **attrs)

    # ---- persistence ----

    def save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "nodes": [{"id": n, **a} for n, a in self.graph.nodes(data=True)],
            "edges": [{"source": s, "target": t, **a} for s, t, a in self.graph.edges(data=True)],
        }
        self._file.write_text(json.dumps(payload), encoding="utf-8")

    def load(self) -> bool:
        """Load a persisted graph. Returns False if the repo has not been indexed yet."""
        if not self._file.is_file():
            return False
        payload = json.loads(self._file.read_text(encoding="utf-8"))
        self.graph = nx.MultiDiGraph()
        for node in payload["nodes"]:
            self.graph.add_node(node.pop("id"), **node)
        for edge in payload["edges"]:
            source, target = edge.pop("source"), edge.pop("target")
            self.graph.add_edge(source, target, key=edge["relation"], **edge)
        return True

    # ---- querying (used by agent tools) ----

    def node(self, nid: str) -> dict[str, Any] | None:
        if nid not in self.graph:
            return None
        return {"id": nid, **self.graph.nodes[nid]}

    def find(self, name: str, kind: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Case-insensitive lookup by name; exact matches first, then suffix, then substring."""
        needle = name.lower()
        scored = []
        for nid, attrs in self.graph.nodes(data=True):
            if kind and attrs.get("kind") != kind:
                continue
            candidate = str(attrs.get("name", "")).lower()
            if candidate == needle:
                rank = 0
            elif candidate.endswith("." + needle) or candidate.endswith("/" + needle):
                rank = 1
            elif needle in candidate:
                rank = 2
            else:
                continue
            scored.append((rank, attrs.get("external", False), nid))
        scored.sort()
        return [self.node(nid) for _, _, nid in scored[:limit]]

    def neighbors(
        self, nid: str, relations: Iterable[str] | None = None, direction: str = "out"
    ) -> list[dict[str, Any]]:
        """Direct neighbours as [{"id", "relation", "direction", ...node attrs}]."""
        return [
            {**self.node(other), "relation": rel, "direction": d}
            for other, rel, d in self._edges(nid, set(relations) if relations else None, direction)
        ]

    def trace(
        self,
        nid: str,
        relations: Iterable[str] | None = None,
        direction: str = "out",
        max_depth: int = 3,
    ) -> list[dict[str, Any]]:
        """Breadth-first walk from nid. Returns edges as
        [{"source", "relation", "target", "depth"}], ordered by depth.

        direction="out" follows a feature flow (FR-5.1);
        direction="in"  finds what depends on nid (FR-5.2).
        """
        if nid not in self.graph:
            return []
        wanted = set(relations) if relations else None
        depth_limit = max(1, min(max_depth, MAX_DEPTH))
        seen = {nid}
        queue = deque([(nid, 0)])
        edges: list[dict[str, Any]] = []
        while queue and len(edges) < MAX_RESULTS:
            current, depth = queue.popleft()
            if depth >= depth_limit:
                continue
            for other, rel, d in self._edges(current, wanted, direction):
                source, target = (current, other) if d == "out" else (other, current)
                edges.append({"source": source, "relation": rel, "target": target, "depth": depth + 1})
                if other not in seen:
                    seen.add(other)
                    queue.append((other, depth + 1))
        return edges[:MAX_RESULTS]

    def impact(self, nid: str, max_depth: int = 3) -> list[dict[str, Any]]:
        """Components that may break if nid changes (FR-5.2)."""
        return self.trace(nid, relations=DEPENDENCY_RELATIONS, direction="in", max_depth=max_depth)

    def _edges(self, nid: str, relations: set[str] | None, direction: str):
        if nid not in self.graph:
            return
        if direction not in ("out", "in", "both"):
            raise ValueError(f"direction must be out, in or both, not {direction!r}")
        if direction in ("out", "both"):
            for _, target, rel in self.graph.out_edges(nid, keys=True):
                if relations is None or rel in relations:
                    yield target, rel, "out"
        if direction in ("in", "both"):
            for source, _, rel in self.graph.in_edges(nid, keys=True):
                if relations is None or rel in relations:
                    yield source, rel, "in"
