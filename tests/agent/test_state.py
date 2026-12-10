"""Agent state initialisation, request-mode validation and provider isolation."""

from __future__ import annotations

from typing import TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import ValidationError

from app.agent.contracts import (
    AgentRequest,
    Citation,
    ConversationTurn,
    ProviderName,
    ProviderSelection,
    RequestMode,
)
from app.agent.llm_config import MissingAPIKeyError, load_agent_settings
from app.agent.state import (
    AgentState,
    CandidateResponse,
    CitationCheck,
    DuplicateCandidateError,
    InvalidRequestModeError,
    ProviderError,
    ProviderState,
    VerificationResult,
    candidate_from_provider_state,
    initial_agent_state,
    initial_provider_state,
    merge_candidates,
    parse_request_mode,
)


def _request(**overrides) -> AgentRequest:
    base = dict(
        repo_id="repo-1", query="Where is login handled?", mode=RequestMode.CHAT,
        provider=ProviderSelection.BEST, user_id="u1",
        history=(ConversationTurn(role="user", content="hi"),
                 ConversationTurn(role="assistant", content="hello")),
    )
    return AgentRequest(**(base | overrides))


# --------------------------------------------------------------------------- #
# Request mode validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("chat", RequestMode.CHAT),
    ("ANALYZE", RequestMode.ANALYZE),
    ("generate-tests", RequestMode.GENERATE_TESTS),
    ("generate_tests", RequestMode.GENERATE_TESTS),
    (RequestMode.CHAT, RequestMode.CHAT),
])
def test_parse_valid_modes(raw, expected) -> None:
    assert parse_request_mode(raw) is expected


@pytest.mark.parametrize("raw", ["", "summarize", "tests", "generate tests"])
def test_parse_invalid_modes(raw: str) -> None:
    with pytest.raises(InvalidRequestModeError):
        parse_request_mode(raw)


def test_request_defaults_to_groq() -> None:
    req = AgentRequest(repo_id="r", query="q", mode=RequestMode.CHAT)
    assert req.provider is ProviderSelection.GROQ


@pytest.mark.parametrize("value", ["openai", "gemini", "groq", "best"])
def test_request_accepts_every_selectable_provider(value: str) -> None:
    req = AgentRequest(repo_id="r", query="q", mode=RequestMode.CHAT, provider=value)
    assert req.provider.value == value


def test_request_model_rejects_unknown_mode() -> None:
    with pytest.raises(ValidationError):
        _request(mode="refactor")


def test_request_model_rejects_unknown_provider() -> None:
    with pytest.raises(ValidationError):
        _request(provider="claude")


def test_request_model_requires_non_empty_query_and_repo() -> None:
    with pytest.raises(ValidationError):
        _request(query="")
    with pytest.raises(ValidationError):
        _request(repo_id="")


# --------------------------------------------------------------------------- #
# Initialisation
# --------------------------------------------------------------------------- #
def test_initial_agent_state(settings) -> None:
    state = initial_agent_state(_request(), settings)
    assert state["repo_id"] == "repo-1"
    assert state["user_id"] == "u1"
    assert state["mode"] is RequestMode.CHAT
    assert state["provider_selection"] is ProviderSelection.BEST
    assert state["providers"] == tuple(ProviderName)
    assert state["allowed_tools"] == ()          # Router fills this in
    assert state["max_repair_attempts"] == settings.max_repair_attempts
    assert state["candidates"] == {}
    assert state["provider_errors"] == []
    assert state["evaluation_scores"] == {}
    assert state["final_response"] is None
    assert set(state) == set(AgentState.__annotations__)


def test_initial_agent_state_single_provider(settings) -> None:
    state = initial_agent_state(_request(provider=ProviderSelection.GROQ), settings)
    assert state["providers"] == (ProviderName.GROQ,)


def test_initial_agent_state_fails_fast_on_missing_key(fake_env) -> None:
    del fake_env["OPENAI_API_KEY"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingAPIKeyError):
        initial_agent_state(_request(provider=ProviderSelection.OPENAI), s)


def test_initial_provider_state(settings) -> None:
    agent = initial_agent_state(_request(), settings)
    agent["allowed_tools"] = ("search", "read")
    ps = initial_provider_state(agent, ProviderName.GEMINI)
    assert ps["provider"] is ProviderName.GEMINI
    assert ps["allowed_tools"] == ("search", "read")
    assert [type(m) for m in ps["messages"]] == [HumanMessage, AIMessage, HumanMessage]
    assert ps["messages"][-1].content == "Where is login handled?"
    assert ps["repair_attempts"] == 0
    assert ps["max_repair_attempts"] == settings.max_repair_attempts
    assert ps["verification"] is None and ps["draft_answer"] is None
    assert set(ps) == set(ProviderState.__annotations__)


def test_provider_state_rejects_unselected_provider(settings) -> None:
    agent = initial_agent_state(_request(provider=ProviderSelection.GROQ), settings)
    with pytest.raises(ValueError):
        initial_provider_state(agent, ProviderName.OPENAI)


# --------------------------------------------------------------------------- #
# Candidate isolation
# --------------------------------------------------------------------------- #
def test_provider_states_share_no_mutable_objects(settings) -> None:
    agent = initial_agent_state(_request(), settings)
    a = initial_provider_state(agent, ProviderName.OPENAI)
    b = initial_provider_state(agent, ProviderName.GROQ)
    for key, value in a.items():
        if isinstance(value, (list, dict)):
            assert value is not b[key], f"'{key}' is shared"
    for ma, mb in zip(a["messages"], b["messages"], strict=True):
        assert ma is not mb

    a["messages"].append(AIMessage(content="openai-only"))
    a["citations"].append(Citation(path="x.py", start_line=1, end_line=1))
    a["repair_attempts"] = 2
    assert len(b["messages"]) == 3
    assert b["citations"] == [] and b["repair_attempts"] == 0


def test_candidates_are_immutable() -> None:
    c = CandidateResponse(provider=ProviderName.GROQ, answer="a")
    with pytest.raises(ValidationError):
        c.answer = "changed"  # type: ignore[misc]


def test_merge_candidates_keeps_each_provider() -> None:
    o = CandidateResponse(provider=ProviderName.OPENAI, answer="o")
    g = CandidateResponse(provider=ProviderName.GROQ, answer="g")
    merged = merge_candidates({ProviderName.OPENAI: o}, {ProviderName.GROQ: g})
    assert merged == {ProviderName.OPENAI: o, ProviderName.GROQ: g}
    assert merge_candidates(merged, {ProviderName.GROQ: g}) == merged  # idempotent


def test_merge_candidates_refuses_overwrite() -> None:
    first = CandidateResponse(provider=ProviderName.GROQ, answer="first")
    second = CandidateResponse(provider=ProviderName.GROQ, answer="second")
    with pytest.raises(DuplicateCandidateError):
        merge_candidates({ProviderName.GROQ: first}, {ProviderName.GROQ: second})


def test_candidate_from_provider_state(settings) -> None:
    agent = initial_agent_state(_request(), settings)
    ps = initial_provider_state(agent, ProviderName.GROQ)
    cit = Citation(path="app/views.py", start_line=1, end_line=3)
    ps.update(
        draft_answer="Login is in app/views.py",
        citations=[cit],
        verification=VerificationResult(
            passed=True, checks=(CitationCheck(citation=cit, valid=True),)),
        repair_attempts=1,
    )
    cand = candidate_from_provider_state(ps)
    assert cand.verified and cand.citations == (cit,) and cand.repair_attempts == 1
    ps["citations"].append(Citation(path="b.py", start_line=1, end_line=1))
    assert cand.citations == (cit,)  # frozen snapshot


def test_verification_errors_are_listed() -> None:
    bad = Citation(path="missing.py", start_line=4, end_line=9)
    v = VerificationResult(passed=False, checks=(
        CitationCheck(citation=bad, valid=False, reason="file not found"),))
    assert v.errors == ("missing.py:4-9: file not found",)


def test_provider_error_redacts_keys(settings, fake_env) -> None:
    exc = RuntimeError(f"bad key {fake_env['GROQ_API_KEY']}")
    err = ProviderError.from_exception(ProviderName.GROQ, "investigate", exc, settings)
    assert fake_env["GROQ_API_KEY"] not in err.message
    assert err.error_type == "RuntimeError"


def test_parallel_provider_runs_stay_isolated_in_langgraph(settings) -> None:
    """Fan out with Send like ``best`` mode will: each branch gets its own
    ProviderState and only frozen candidates/errors come back."""

    class _Branch(TypedDict):
        ps: ProviderState

    seen_messages: dict[ProviderName, int] = {}

    def fan_out(state: AgentState) -> list[Send]:
        return [Send("investigate", {"ps": initial_provider_state(state, p)})
                for p in state["providers"]]

    def investigate(branch: _Branch) -> dict:
        ps = branch["ps"]
        ps["messages"].append(AIMessage(content=f"from {ps['provider']}"))
        seen_messages[ps["provider"]] = len(ps["messages"])
        if ps["provider"] is ProviderName.GEMINI:
            err = ProviderError(provider=ps["provider"], stage="investigate",
                                error_type="Timeout", message="timed out")
            return {"provider_errors": [err]}
        ps["draft_answer"] = f"answer by {ps['provider']}"
        return {"candidates": {ps["provider"]: candidate_from_provider_state(ps)}}

    g = StateGraph(AgentState)
    g.add_node("investigate", investigate)
    g.add_conditional_edges(START, fan_out, ["investigate"])
    g.add_edge("investigate", END)
    out = g.compile().invoke(initial_agent_state(_request(), settings))

    assert set(out["candidates"]) == {ProviderName.OPENAI, ProviderName.GROQ}
    assert out["candidates"][ProviderName.GROQ].answer == "answer by groq"
    assert [e.provider for e in out["provider_errors"]] == [ProviderName.GEMINI]
    # Each branch saw only its own history + its own reply.
    assert set(seen_messages.values()) == {4}
