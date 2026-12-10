"""Integration contracts between the LangGraph agent and teammates' modules.

This module defines *interfaces only*: the data records exchanged with the
stores, the agent's request/response shapes for the FastAPI routes, and
``typing.Protocol`` classes that the real implementations (owned by other
team members) must satisfy:

==========================  ==========================  =====================
Protocol                    Expected implementation     Architecture node
==========================  ==========================  =====================
``VectorRetriever``         ``app/stores/vector.py``    CHROMA (ChromaDB)
``KeywordRetriever``        ``app/stores/bm25.py``      BM25 (rank_bm25)
``CodeGraphStore``          ``app/stores/graph.py``     CGRAPH (NetworkX)
``WorkspaceReader``         ``app/stores/workspace.py`` FILES
``ImageStore``              ``app/stores/workspace.py`` FILES (images)
``ResultStore``             ``app/db.py``               SQL (SQLite)
==========================  ==========================  =====================

Nothing here talks to ChromaDB, BM25, NetworkX, the filesystem or SQLite.
The agent receives concrete implementations through :class:`AgentDependencies`
and checks them with :func:`validate_dependencies` before a run.

Conventions shared by every contract:

* ``path`` is POSIX-style and relative to the repository root.
* Line numbers are 1-based and ranges are inclusive (``start_line <= end_line``).
* Every store call is scoped by ``repo_id``; implementations must never return
  data belonging to another repository.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = [
    "AgentDependencies",
    "AgentRequest",
    "AgentResponse",
    "AgentResultRecord",
    "Citation",
    "CodeGraphStore",
    "ContractViolationError",
    "ConversationTurn",
    "GraphEdge",
    "GraphNode",
    "GraphResult",
    "ImageData",
    "ImageRef",
    "ImageStore",
    "KeywordRetriever",
    "Modality",
    "ProviderName",
    "ProviderSelection",
    "RequestMode",
    "ResultStore",
    "RetrievalSource",
    "RetrievedChunk",
    "TaskType",
    "ToolName",
    "VectorRetriever",
    "WorkspaceReader",
    "contract_problems",
    "validate_dependencies",
]


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
class RequestMode(StrEnum):
    """Which API endpoint the request came from (architecture R3/R4/R5)."""

    CHAT = "chat"
    ANALYZE = "analyze"
    GENERATE_TESTS = "generate-tests"


class ProviderName(StrEnum):
    """A concrete LLM provider able to run an investigation."""

    OPENAI = "openai"
    GEMINI = "gemini"
    GROQ = "groq"


class ProviderSelection(StrEnum):
    """What the user may choose: one provider, or ``best`` of all available."""

    OPENAI = "openai"
    GEMINI = "gemini"
    GROQ = "groq"
    BEST = "best"


class Modality(StrEnum):
    """Source modality of a chunk, mirroring the ingestion parsers."""

    CODE = "code"
    DOC = "doc"
    CONFIG = "config"
    LOG = "log"
    TEST = "test"
    IMAGE = "image"


class ToolName(StrEnum):
    """Read-only tools the Investigator may call (ToolNode)."""

    SEMANTIC_SEARCH = "semantic_search"   # ChromaDB
    KEYWORD_SEARCH = "keyword_search"     # BM25
    GRAPH_TRAVERSE = "graph_traverse"     # NetworkX code graph
    READ_FILE = "read_file"               # workspace files
    FIND_IMAGES = "find_images"           # ingested screenshots
    STATIC_SCAN = "static_scan"           # bandit + ruff, read-only


class TaskType(StrEnum):
    """Prompt template chosen by the Router within a request mode."""

    QUESTION_ANSWERING = "question_answering"
    CODE_EXPLANATION = "code_explanation"
    BUG_INVESTIGATION = "bug_investigation"
    SECURITY_ANALYSIS = "security_analysis"
    CODE_QUALITY = "code_quality"
    TEST_GENERATION = "test_generation"


RetrievalSource = Literal["vector", "bm25", "hybrid"]


class _Frozen(BaseModel):
    """Base for immutable records; forbids unknown fields to catch contract drift."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- #
# Records exchanged with the stores
# --------------------------------------------------------------------------- #
class Citation(_Frozen):
    """A pointer from an answer back to evidence in the repository.

    Only the *shape* is validated here (positive, ordered line numbers).
    Whether the file exists and the range fits inside it is the Verifier's job.
    """

    path: str = Field(min_length=1, description="Repo-relative POSIX path.")
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    chunk_id: str | None = None
    modality: Modality = Modality.CODE

    @model_validator(mode="after")
    def _ordered_range(self) -> Citation:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class RetrievedChunk(_Frozen):
    """One chunk returned by semantic or keyword retrieval.

    Mirrors the ingestion ``Chunk`` model (``app/ingest/chunk.py``) plus a score.
    """

    chunk_id: str
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    kind: str = Field(description="e.g. function, class, template, doc_section.")
    modality: Modality
    text: str
    score: float
    source: RetrievalSource
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_citation(self) -> Citation:
        """Build a citation covering this chunk's full line range."""
        return Citation(
            path=self.path,
            start_line=self.start_line,
            end_line=self.end_line,
            chunk_id=self.chunk_id,
            modality=self.modality,
        )


class GraphNode(_Frozen):
    """A node of the code graph (module, function, class, URL, view, template...)."""

    node_id: str
    kind: str
    name: str
    path: str | None = None
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)


class GraphEdge(_Frozen):
    """A directed relation such as ``calls``, ``imports`` or ``routes_to``."""

    source: str
    target: str
    relation: str


class GraphResult(_Frozen):
    """Sub-graph returned by a traversal."""

    root_ids: tuple[str, ...]
    nodes: tuple[GraphNode, ...] = ()
    edges: tuple[GraphEdge, ...] = ()


class ImageRef(_Frozen):
    """Reference to an ingested screenshot or diagram in the workspace."""

    image_id: str
    path: str
    description: str = ""
    ui_elements: tuple[dict[str, Any], ...] = ()
    linked_paths: tuple[str, ...] = Field(
        default=(), description="Views/templates the cross-modal linker connected."
    )


class ImageData(_Frozen):
    """Raw bytes of an original image, for the Vision Check."""

    image_id: str
    mime_type: str
    content: bytes


# --------------------------------------------------------------------------- #
# FastAPI-facing request/response (proposed for app/schemas.py)
# --------------------------------------------------------------------------- #
class ConversationTurn(_Frozen):
    """One prior message in a chat session."""

    role: Literal["user", "assistant"]
    content: str


class AgentRequest(_Frozen):
    """Everything the agent needs from ``POST /api/chat|analyze|generate-tests``."""

    repo_id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    mode: RequestMode
    provider: ProviderSelection = Field(
        default=ProviderSelection.GROQ,
        description="openai, gemini, groq or best (all available, best answer wins).",
    )
    history: tuple[ConversationTurn, ...] = ()
    target: str | None = Field(
        default=None, description="File, function or class for analyze/generate-tests."
    )
    user_id: str | None = None


class AgentResponse(_Frozen):
    """What the agent returns to the route (and the route to the UI)."""

    repo_id: str
    mode: RequestMode
    provider: ProviderName | None = Field(
        description="Provider whose answer was selected; None if all failed."
    )
    answer: str
    citations: tuple[Citation, ...] = ()
    verified: bool
    evaluation_score: float | None = None
    provider_errors: dict[str, str] = Field(default_factory=dict)


class AgentResultRecord(_Frozen):
    """Row handed to :class:`ResultStore` for SQLite persistence."""

    user_id: str | None
    request: AgentRequest
    response: AgentResponse
    created_at: datetime


# --------------------------------------------------------------------------- #
# Protocols implemented by teammates
# --------------------------------------------------------------------------- #
@runtime_checkable
class VectorRetriever(Protocol):
    """Semantic search over ChromaDB.

    The implementation embeds ``text`` with all-MiniLM-L6-v2 itself, so the
    agent never loads an embedding model.
    """

    def query(self, repo_id: str, text: str, k: int) -> Sequence[RetrievedChunk]:
        """Return up to ``k`` chunks, best first, with ``source="vector"``."""
        ...


@runtime_checkable
class KeywordRetriever(Protocol):
    """Keyword search over the rank_bm25 index."""

    def query(self, repo_id: str, text: str, k: int) -> Sequence[RetrievedChunk]:
        """Return up to ``k`` chunks, best first, with ``source="bm25"``."""
        ...


@runtime_checkable
class CodeGraphStore(Protocol):
    """Read-only access to the NetworkX code graph."""

    def find_nodes(self, repo_id: str, name: str, limit: int) -> Sequence[GraphNode]:
        """Look up nodes whose name or qualified name matches ``name``."""
        ...

    def neighbors(
        self,
        repo_id: str,
        node_id: str,
        relation: str | None,
        direction: Literal["in", "out", "both"],
        depth: int,
    ) -> GraphResult:
        """Breadth-first traversal from ``node_id`` up to ``depth`` hops."""
        ...


@runtime_checkable
class WorkspaceReader(Protocol):
    """Read-only, path-traversal-safe access to the cloned repository."""

    def file_exists(self, repo_id: str, path: str) -> bool:
        """True only for a regular file inside the repo root (symlinks resolved)."""
        ...

    def line_count(self, repo_id: str, path: str) -> int:
        """Number of lines in the file. Raises ``FileNotFoundError`` if absent."""
        ...

    def read_lines(self, repo_id: str, path: str, start_line: int, end_line: int) -> str:
        """Return the inclusive 1-based line range as text."""
        ...


@runtime_checkable
class ImageStore(Protocol):
    """Lookup of ingested images and their original bytes."""

    def find_images(self, repo_id: str, query: str, k: int) -> Sequence[ImageRef]:
        """Images relevant to ``query`` (by description, UI elements or links)."""
        ...

    def load_image(self, repo_id: str, image_id: str) -> ImageData:
        """Original image bytes. Raises ``FileNotFoundError`` if absent."""
        ...


@runtime_checkable
class ResultStore(Protocol):
    """SQLite persistence of final answers."""

    def save_result(self, record: AgentResultRecord) -> str:
        """Persist ``record`` and return its result id."""
        ...


# --------------------------------------------------------------------------- #
# Dependency bundle
# --------------------------------------------------------------------------- #
class ContractViolationError(TypeError):
    """A supplied dependency does not implement its required protocol."""


@dataclass(frozen=True, slots=True)
class AgentDependencies:
    """Concrete implementations injected into the agent at run time."""

    vector: VectorRetriever
    keyword: KeywordRetriever
    graph: CodeGraphStore
    workspace: WorkspaceReader
    images: ImageStore
    results: ResultStore


_REQUIRED_PROTOCOLS: dict[str, type] = {
    "vector": VectorRetriever,
    "keyword": KeywordRetriever,
    "graph": CodeGraphStore,
    "workspace": WorkspaceReader,
    "images": ImageStore,
    "results": ResultStore,
}


_P = inspect.Parameter
_POSITIONAL = (_P.POSITIONAL_ONLY, _P.POSITIONAL_OR_KEYWORD)
_VARIADIC = (_P.VAR_POSITIONAL, _P.VAR_KEYWORD)


def _protocol_methods(protocol: type) -> dict[str, inspect.Signature]:
    """Public methods declared on ``protocol`` with their signatures."""
    return {
        name: inspect.signature(member)
        for name, member in vars(protocol).items()
        if not name.startswith("_") and inspect.isfunction(member)
    }


def _method_problems(name: str, expected: inspect.Signature, method: Any) -> list[str]:
    """Compare a bound implementation method against the protocol signature.

    The agent may call contract methods positionally or by keyword, so the
    implementation must:

    * accept every protocol parameter under the same name, in the same
      positional order (unless it takes ``*args``/``**kwargs`` instead),
    * not make any parameter positional-only,
    * not require any extra parameter the agent will never pass.

    Return types are not compared (annotations may be strings or differ in
    spelling); the behavioural contract tests check returned values.
    """
    try:
        actual = inspect.signature(method)
    except (TypeError, ValueError):  # builtins without signatures: trust them
        return []

    wanted = [p for p in expected.parameters.values() if p.name != "self"]
    params = actual.parameters
    has_var_pos = any(p.kind is _P.VAR_POSITIONAL for p in params.values())
    has_var_kw = any(p.kind is _P.VAR_KEYWORD for p in params.values())
    problems: list[str] = []

    for p in wanted:
        got = params.get(p.name)
        if got is None:
            if not has_var_kw:
                problems.append(f"{name}() is missing parameter '{p.name}'")
        elif got.kind is _P.POSITIONAL_ONLY:
            problems.append(f"{name}() parameter '{p.name}' must accept keywords")
        elif got.kind is _P.KEYWORD_ONLY and not has_var_pos:
            problems.append(f"{name}() parameter '{p.name}' must accept positional use")

    positional = [p.name for p in params.values() if p.kind in _POSITIONAL]
    expected_order = [p.name for p in wanted]
    if not has_var_pos and positional[: len(expected_order)] != expected_order:
        if set(expected_order) <= set(positional):
            problems.append(
                f"{name}() parameters must be in order ({', '.join(expected_order)})"
            )

    wanted_names = {p.name for p in wanted}
    extra_required = [
        p.name for p in params.values()
        if p.name not in wanted_names and p.kind not in _VARIADIC
        and p.default is _P.empty
    ]
    if extra_required:
        problems.append(f"{name}() requires unexpected parameter(s): {', '.join(extra_required)}")
    return problems


def contract_problems(impl: object, protocol: type) -> list[str]:
    """List every way ``impl`` fails to satisfy ``protocol`` (empty if it conforms).

    Public so teammates can assert conformance in their own tests, e.g.
    ``assert contract_problems(ChromaRetriever(...), VectorRetriever) == []``.
    """
    problems: list[str] = []
    for name, signature in _protocol_methods(protocol).items():
        method = getattr(impl, name, None)
        if method is None or not callable(method):
            problems.append(f"missing method {name}()")
            continue
        problems.extend(_method_problems(name, signature, method))
    return problems


def validate_dependencies(deps: AgentDependencies) -> None:
    """Check every dependency's methods and signatures against its protocol.

    Raises:
        ContractViolationError: listing every problem, grouped by dependency.
    """
    problems: list[str] = []
    for f in fields(deps):
        protocol = _REQUIRED_PROTOCOLS[f.name]
        impl = getattr(deps, f.name)
        for problem in contract_problems(impl, protocol):
            problems.append(f"{f.name} ({type(impl).__name__} vs {protocol.__name__}): {problem}")
    if problems:
        raise ContractViolationError("; ".join(problems))
