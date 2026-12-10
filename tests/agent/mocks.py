"""Test-only in-memory stand-ins for teammates' modules and for chat models.

These exist solely so the agent can be tested before the real stores, SQLite
layer and FastAPI routes are merged. They implement the protocols in
``app.agent.contracts`` with deliberately simple logic, and must never be
imported from ``app/``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import ConfigDict, Field

from app.agent.contracts import (
    AgentDependencies,
    AgentResultRecord,
    GraphEdge,
    GraphNode,
    GraphResult,
    ImageData,
    ImageRef,
    RetrievedChunk,
)


def _tokens(text: str) -> set[str]:
    return {t for t in text.lower().replace("_", " ").split() if t}


class _InMemoryRetriever:
    """Ranks chunks by token overlap; scoped by repo_id."""

    source: Literal["vector", "bm25"]

    def __init__(self, chunks: Mapping[str, Sequence[RetrievedChunk]]) -> None:
        self._chunks = {repo: list(cs) for repo, cs in chunks.items()}

    def query(self, repo_id: str, text: str, k: int) -> Sequence[RetrievedChunk]:
        q = _tokens(text)
        scored = [
            (len(q & _tokens(c.text)), c) for c in self._chunks.get(repo_id, [])
        ]
        ranked = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:k]
        return [c.model_copy(update={"score": float(s), "source": self.source})
                for s, c in ranked]


class InMemoryVectorRetriever(_InMemoryRetriever):
    source = "vector"


class InMemoryKeywordRetriever(_InMemoryRetriever):
    source = "bm25"


class InMemoryCodeGraph:
    """Adjacency lists per repo; breadth-first traversal."""

    def __init__(
        self,
        nodes: Mapping[str, Sequence[GraphNode]],
        edges: Mapping[str, Sequence[GraphEdge]],
    ) -> None:
        self._nodes = {r: {n.node_id: n for n in ns} for r, ns in nodes.items()}
        self._edges = {r: list(es) for r, es in edges.items()}

    def find_nodes(self, repo_id: str, name: str, limit: int) -> Sequence[GraphNode]:
        hits = [n for n in self._nodes.get(repo_id, {}).values()
                if name.lower() in n.name.lower()]
        return hits[:limit]

    def neighbors(
        self,
        repo_id: str,
        node_id: str,
        relation: str | None,
        direction: Literal["in", "out", "both"],
        depth: int,
    ) -> GraphResult:
        nodes = self._nodes.get(repo_id, {})
        if node_id not in nodes:
            return GraphResult(root_ids=(node_id,))
        seen, found_edges = {node_id}, []
        frontier: deque[tuple[str, int]] = deque([(node_id, 0)])
        while frontier:
            current, d = frontier.popleft()
            if d >= depth:
                continue
            for e in self._edges.get(repo_id, []):
                if relation is not None and e.relation != relation:
                    continue
                nxt = None
                if direction in ("out", "both") and e.source == current:
                    nxt = e.target
                elif direction in ("in", "both") and e.target == current:
                    nxt = e.source
                if nxt is None:
                    continue
                if e not in found_edges:
                    found_edges.append(e)
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append((nxt, d + 1))
        return GraphResult(
            root_ids=(node_id,),
            nodes=tuple(nodes[n] for n in seen if n in nodes),
            edges=tuple(found_edges),
        )


class InMemoryWorkspace:
    """Files as strings per repo; rejects anything not explicitly present."""

    def __init__(self, files: Mapping[str, Mapping[str, str]]) -> None:
        self._files = {r: dict(fs) for r, fs in files.items()}

    def _text(self, repo_id: str, path: str) -> str:
        try:
            return self._files[repo_id][path]
        except KeyError:
            raise FileNotFoundError(path) from None

    def file_exists(self, repo_id: str, path: str) -> bool:
        return path in self._files.get(repo_id, {})

    def line_count(self, repo_id: str, path: str) -> int:
        return len(self._text(repo_id, path).splitlines())

    def read_lines(self, repo_id: str, path: str, start_line: int, end_line: int) -> str:
        lines = self._text(repo_id, path).splitlines()
        if start_line < 1 or end_line < start_line or end_line > len(lines):
            raise ValueError(f"invalid range {start_line}-{end_line} for {path}")
        return "\n".join(lines[start_line - 1:end_line])


class InMemoryImageStore:
    """Image refs and bytes per repo."""

    def __init__(
        self,
        refs: Mapping[str, Sequence[ImageRef]],
        blobs: Mapping[str, Mapping[str, ImageData]],
    ) -> None:
        self._refs = {r: list(rs) for r, rs in refs.items()}
        self._blobs = {r: dict(bs) for r, bs in blobs.items()}

    def find_images(self, repo_id: str, query: str, k: int) -> Sequence[ImageRef]:
        q = _tokens(query)
        return [r for r in self._refs.get(repo_id, [])
                if q & _tokens(r.description)][:k]

    def load_image(self, repo_id: str, image_id: str) -> ImageData:
        try:
            return self._blobs[repo_id][image_id]
        except KeyError:
            raise FileNotFoundError(image_id) from None


class InMemoryResultStore:
    """Collects saved records in a list."""

    def __init__(self) -> None:
        self.saved: list[AgentResultRecord] = []

    def save_result(self, record: AgentResultRecord) -> str:
        self.saved.append(record)
        return f"result-{len(self.saved)}"


def make_dependencies(
    *,
    chunks: Mapping[str, Sequence[RetrievedChunk]] | None = None,
    files: Mapping[str, Mapping[str, str]] | None = None,
    nodes: Mapping[str, Sequence[GraphNode]] | None = None,
    edges: Mapping[str, Sequence[GraphEdge]] | None = None,
    image_refs: Mapping[str, Sequence[ImageRef]] | None = None,
    image_blobs: Mapping[str, Mapping[str, ImageData]] | None = None,
) -> AgentDependencies:
    """Bundle the in-memory fakes into an ``AgentDependencies``."""
    return AgentDependencies(
        vector=InMemoryVectorRetriever(chunks or {}),
        keyword=InMemoryKeywordRetriever(chunks or {}),
        graph=InMemoryCodeGraph(nodes or {}, edges or {}),
        workspace=InMemoryWorkspace(files or {}),
        images=InMemoryImageStore(image_refs or {}, image_blobs or {}),
        results=InMemoryResultStore(),
    )


# --------------------------------------------------------------------------- #
# Mock chat model
# --------------------------------------------------------------------------- #
def _default_replies() -> Iterator[AIMessage]:
    return iter([AIMessage(content="mock answer")])


class RecordingChatModel(GenericFakeChatModel):
    """Fake chat model that accepts any provider's constructor kwargs.

    Used in place of ChatOpenAI / ChatGoogleGenerativeAI / ChatGroq so unit
    tests never make network or paid calls. The kwargs it was built with are
    kept in ``init_kwargs`` for assertions.
    """

    model_config = ConfigDict(extra="allow")

    messages: Iterator[AIMessage | str] = Field(default_factory=_default_replies)

    @property
    def init_kwargs(self) -> dict[str, Any]:
        return dict(self.__pydantic_extra__ or {})


# --------------------------------------------------------------------------- #
# Scripted chat model for graph tests (supports bind_tools and tool calls)
# --------------------------------------------------------------------------- #
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedChatModel(BaseChatModel):
    """Replays scripted ``AIMessage`` replies; records every prompt it receives.

    ``fail`` makes every call raise (simulates an API/credit error). When the
    script runs out it answers "Insufficient evidence." like an honest model.
    """

    script: list[AIMessage] = Field(default_factory=list)
    received: list[list[Any]] = Field(default_factory=list)
    bound_tools: list[str] = Field(default_factory=list)
    fail: str | None = None

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        self.bound_tools = [t.name for t in tools]
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        self.received.append(list(messages))
        if self.fail:
            raise RuntimeError(self.fail)
        reply = self.script.pop(0) if self.script else AIMessage(content="Insufficient evidence.")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def tool_call(name: str, call_id: str = "c1", **args: Any) -> AIMessage:
    """An AIMessage asking for one tool call."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id,
                                              "type": "tool_call"}])
