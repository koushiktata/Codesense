"""Typed LangGraph state for the CodeSense agent.

Two levels of state keep providers isolated, which matters most in ``best`` mode:

``AgentState`` (one per request)
    The request, the resolved providers, and *only immutable results*
    collected from each provider: candidates, errors, evaluation scores and
    the selected final response.

``ProviderState`` (one per provider investigation)
    The working state of a single provider's Investigator loop: messages,
    retrieved chunks, graph results, tool calls, static findings, vision
    results, citations, verification and repair attempts.

A provider never sees another provider's ``ProviderState``. Each one starts
from :func:`initial_provider_state`, which builds fresh containers and fresh
message objects, and hands back a frozen :class:`CandidateResponse` via
:func:`candidate_from_provider_state`. Candidates are merged into
``AgentState`` by :func:`merge_candidates`, which refuses to overwrite a
provider's existing entry.

All records are frozen pydantic models with tuple fields, so a record shared
between states cannot be mutated in place.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, ConfigDict, Field

from app.agent.contracts import (
    AgentRequest,
    AgentResponse,
    Citation,
    ConversationTurn,
    GraphResult,
    ProviderName,
    ProviderSelection,
    RequestMode,
    RetrievedChunk,
    TaskType,
)
from app.agent.llm_config import AgentSettings, redact_secrets, resolve_providers

__all__ = [
    "AgentState",
    "CandidateResponse",
    "CitationCheck",
    "DuplicateCandidateError",
    "EvaluationScore",
    "InvalidRequestModeError",
    "ProviderError",
    "ProviderState",
    "StaticFinding",
    "ToolCallRecord",
    "VerificationResult",
    "VisionResult",
    "candidate_from_provider_state",
    "initial_agent_state",
    "initial_provider_state",
    "merge_candidates",
    "merge_scores",
    "parse_request_mode",
]


class InvalidRequestModeError(ValueError):
    """The request mode is not chat, analyze or generate-tests."""


class DuplicateCandidateError(ValueError):
    """A provider tried to write a second candidate or score into AgentState."""


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- #
# Records produced inside an investigation
# --------------------------------------------------------------------------- #
class ToolCallRecord(_Record):
    """Audit entry for one ToolNode execution."""

    call_id: str
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    result_summary: str = ""
    error: str | None = None


class StaticFinding(_Record):
    """One Bandit or Ruff finding (read-only scan)."""

    tool: Literal["bandit", "ruff"]
    rule_id: str
    message: str
    path: str
    start_line: int = Field(ge=1)
    end_line: int | None = Field(default=None, ge=1)
    severity: str | None = None
    remediation: str | None = None


class VisionResult(_Record):
    """Output of the Vision Check for one image."""

    image_id: str
    summary: str
    provider: str | None = None
    model: str | None = None
    findings: tuple[str, ...] = ()
    citations: tuple[Citation, ...] = ()


class CitationCheck(_Record):
    """The Verifier's verdict on one citation."""

    citation: Citation
    valid: bool
    reason: str | None = None


class VerificationResult(_Record):
    """The Verifier's verdict on a whole draft."""

    passed: bool
    checks: tuple[CitationCheck, ...] = ()

    @property
    def errors(self) -> tuple[str, ...]:
        """Reasons for every failed citation, for the repair prompt."""
        return tuple(
            f"{c.citation.path}:{c.citation.start_line}-{c.citation.end_line}: {c.reason}"
            for c in self.checks
            if not c.valid
        )


Stage = Literal["config", "investigate", "tools", "vision", "verify", "evaluate"]


class ProviderError(_Record):
    """A failure scoped to one provider; never contains secrets."""

    provider: ProviderName
    stage: Stage
    error_type: str
    message: str

    @classmethod
    def from_exception(
        cls,
        provider: ProviderName,
        stage: Stage,
        exc: BaseException,
        settings: AgentSettings,
    ) -> ProviderError:
        """Build an error record with any API key redacted from the message."""
        return cls(
            provider=provider,
            stage=stage,
            error_type=type(exc).__name__,
            message=redact_secrets(str(exc), settings)[:500],
        )


class CandidateResponse(_Record):
    """One provider's finished, self-verified answer (or failure)."""

    provider: ProviderName
    answer: str
    citations: tuple[Citation, ...] = ()
    verification: VerificationResult | None = None
    repair_attempts: int = Field(default=0, ge=0)
    static_findings: tuple[StaticFinding, ...] = ()
    vision_results: tuple[VisionResult, ...] = ()
    error: ProviderError | None = None

    @property
    def verified(self) -> bool:
        """True only if the Verifier ran and every citation passed."""
        return self.verification is not None and self.verification.passed


class EvaluationScore(_Record):
    """The Response Evaluator's score for one candidate."""

    provider: ProviderName
    total: float = Field(ge=0.0, le=1.0)
    components: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Reducers
# --------------------------------------------------------------------------- #
def _merge_unique(left: Mapping[ProviderName, Any] | None,
                  right: Mapping[ProviderName, Any] | None,
                  what: str) -> dict[ProviderName, Any]:
    merged = dict(left or {})
    for provider, value in (right or {}).items():
        if provider in merged and merged[provider] != value:
            raise DuplicateCandidateError(f"{what} for '{provider}' already recorded")
        merged[provider] = value
    return merged


def merge_candidates(
    left: Mapping[ProviderName, CandidateResponse] | None,
    right: Mapping[ProviderName, CandidateResponse] | None,
) -> dict[ProviderName, CandidateResponse]:
    """Reducer: add each provider's candidate exactly once (parallel-safe)."""
    return _merge_unique(left, right, "candidate")


def merge_scores(
    left: Mapping[ProviderName, EvaluationScore] | None,
    right: Mapping[ProviderName, EvaluationScore] | None,
) -> dict[ProviderName, EvaluationScore]:
    """Reducer: add each provider's evaluation score exactly once."""
    return _merge_unique(left, right, "score")


# --------------------------------------------------------------------------- #
# Graph states
# --------------------------------------------------------------------------- #
class ProviderState(TypedDict):
    """Private working state of one provider's investigation."""

    # Request context (read-only copies)
    provider: ProviderName
    repo_id: str
    query: str
    mode: RequestMode
    target: str | None
    task: TaskType
    allowed_tools: tuple[str, ...]
    # Investigator loop
    messages: Annotated[list[AnyMessage], add_messages]
    retrieved_chunks: Annotated[list[RetrievedChunk], operator.add]
    graph_results: Annotated[list[GraphResult], operator.add]
    tool_calls: Annotated[list[ToolCallRecord], operator.add]
    static_findings: Annotated[list[StaticFinding], operator.add]
    vision_results: Annotated[list[VisionResult], operator.add]
    # Draft, verification and repair
    draft_answer: str | None
    citations: list[Citation]
    verification: VerificationResult | None
    repair_attempts: int
    max_repair_attempts: int
    errors: Annotated[list[ProviderError], operator.add]


class AgentState(TypedDict):
    """Request-level state shared by Router, Response Evaluator and Final Answer."""

    # Request
    repo_id: str
    user_id: str | None
    query: str
    mode: RequestMode
    target: str | None
    history: tuple[ConversationTurn, ...]
    provider_selection: ProviderSelection
    providers: tuple[ProviderName, ...]
    # Set by the Router
    task: TaskType | None
    allowed_tools: tuple[str, ...]
    max_repair_attempts: int
    # Results collected from isolated provider runs
    candidates: Annotated[dict[ProviderName, CandidateResponse], merge_candidates]
    provider_errors: Annotated[list[ProviderError], operator.add]
    evaluation_scores: Annotated[dict[ProviderName, EvaluationScore], merge_scores]
    final_response: AgentResponse | None


# --------------------------------------------------------------------------- #
# Construction helpers
# --------------------------------------------------------------------------- #
def parse_request_mode(value: str | RequestMode) -> RequestMode:
    """Normalise ``chat`` / ``analyze`` / ``generate-tests``.

    Underscores are accepted for ``generate_tests``.

    Raises:
        InvalidRequestModeError: for any other value.
    """
    if isinstance(value, RequestMode):
        return value
    normalised = str(value).strip().lower().replace("_", "-")
    try:
        return RequestMode(normalised)
    except ValueError:
        allowed = ", ".join(m.value for m in RequestMode)
        raise InvalidRequestModeError(
            f"Unknown mode {value!r}; expected one of: {allowed}"
        ) from None


def initial_agent_state(request: AgentRequest, settings: AgentSettings) -> AgentState:
    """Build the starting ``AgentState`` for a validated request.

    Provider selection is resolved here so configuration problems fail fast,
    before any graph node runs.

    Raises:
        ProviderConfigError: (from :func:`resolve_providers`) if the selection
            cannot be satisfied.
    """
    return AgentState(
        repo_id=request.repo_id,
        user_id=request.user_id,
        query=request.query,
        mode=request.mode,
        target=request.target,
        history=request.history,
        provider_selection=request.provider,
        providers=resolve_providers(request.provider, settings),
        task=None,
        allowed_tools=(),
        max_repair_attempts=settings.max_repair_attempts,
        candidates={},
        provider_errors=[],
        evaluation_scores={},
        final_response=None,
    )


def _history_to_messages(history: tuple[ConversationTurn, ...]) -> list[AnyMessage]:
    """Fresh LangChain message objects; never shared between providers."""
    return [
        HumanMessage(content=t.content) if t.role == "user" else AIMessage(content=t.content)
        for t in history
    ]


def initial_provider_state(agent_state: AgentState, provider: ProviderName) -> ProviderState:
    """Build an isolated ``ProviderState`` for one provider's investigation.

    Every mutable container is new, and conversation messages are rebuilt
    from the immutable history, so nothing is shared with other providers.

    Raises:
        ValueError: if ``provider`` was not resolved for this request.
    """
    if provider not in agent_state["providers"]:
        raise ValueError(f"Provider '{provider}' was not selected for this request")
    return ProviderState(
        provider=provider,
        repo_id=agent_state["repo_id"],
        query=agent_state["query"],
        mode=agent_state["mode"],
        target=agent_state["target"],
        task=agent_state["task"] or TaskType.QUESTION_ANSWERING,
        allowed_tools=tuple(agent_state["allowed_tools"]),
        messages=[*_history_to_messages(agent_state["history"]),
                  HumanMessage(content=agent_state["query"])],
        retrieved_chunks=[],
        graph_results=[],
        tool_calls=[],
        static_findings=[],
        vision_results=[],
        draft_answer=None,
        citations=[],
        verification=None,
        repair_attempts=0,
        max_repair_attempts=agent_state["max_repair_attempts"],
        errors=[],
    )


def candidate_from_provider_state(state: ProviderState) -> CandidateResponse:
    """Freeze a finished investigation into the record handed back to AgentState."""
    return CandidateResponse(
        provider=state["provider"],
        answer=state["draft_answer"] or "",
        citations=tuple(state["citations"]),
        verification=state["verification"],
        repair_attempts=state["repair_attempts"],
        static_findings=tuple(state["static_findings"]),
        vision_results=tuple(state["vision_results"]),
        # A side failure (e.g. Vision Check) never discards a drafted answer.
        error=state["errors"][-1] if state["errors"] and not (state["draft_answer"] or "").strip() else None,
    )
