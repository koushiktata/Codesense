"""Router: mode routing, tool restrictions, provider selection, isolation."""

from __future__ import annotations

import pytest
from langgraph.graph import END, START, StateGraph

from app.agent.contracts import (
    AgentRequest,
    ProviderName,
    ProviderSelection,
    RequestMode,
    TaskType,
    ToolName,
)
from app.agent.llm_config import (
    InvalidProviderSelectionError,
    MissingAPIKeyError,
    MissingModelError,
    NoProviderAvailableError,
    load_agent_settings,
)
from app.agent.nodes import (
    MODE_TOOLS,
    InvalidRepoIdError,
    ToolNotAllowedError,
    classify_task,
    ensure_tool_allowed,
    make_router_node,
    route_request,
)
from app.agent.state import AgentState, InvalidRequestModeError, initial_agent_state


@pytest.mark.parametrize("mode,query,task", [
    ("chat", "Where is the login view?", TaskType.QUESTION_ANSWERING),
    ("chat", "Explain how checkout works", TaskType.CODE_EXPLANATION),
    ("analyze", "Find security vulnerabilities in auth", TaskType.SECURITY_ANALYSIS),
    ("analyze", "Why does upload crash with a traceback?", TaskType.BUG_INVESTIGATION),
    ("analyze", "Review the payments module", TaskType.CODE_QUALITY),
    ("generate-tests", "Explain and test the security of login", TaskType.TEST_GENERATION),
])
def test_task_within_endpoint_mode(settings, mode, query, task) -> None:
    d = route_request(mode, query, "repo-1", "groq", settings)
    assert d.mode.value == mode and d.task is task


def test_classify_never_changes_mode() -> None:
    assert classify_task(RequestMode.CHAT, "security bug") in (
        TaskType.QUESTION_ANSWERING, TaskType.CODE_EXPLANATION)


def test_allowed_tools_per_mode(settings) -> None:
    chat = route_request("chat", "q", "r", "groq", settings).allowed_tools
    analyze = route_request("analyze", "q", "r", "groq", settings).allowed_tools
    tests = route_request("generate-tests", "q", "r", "groq", settings).allowed_tools
    assert ToolName.STATIC_SCAN not in chat and ToolName.STATIC_SCAN in analyze
    assert set(analyze) == set(ToolName)
    assert ToolName.FIND_IMAGES not in tests and ToolName.STATIC_SCAN not in tests
    assert all(ToolName.READ_FILE in t for t in MODE_TOOLS.values())


def test_tool_guard() -> None:
    allowed = MODE_TOOLS[RequestMode.CHAT]
    assert ensure_tool_allowed("read_file", allowed) is ToolName.READ_FILE
    with pytest.raises(ToolNotAllowedError):
        ensure_tool_allowed("static_scan", allowed)
    with pytest.raises(ToolNotAllowedError):
        ensure_tool_allowed("write_file", allowed)  # no write tool exists


@pytest.mark.parametrize("repo_id", ["", "../other", "a/b", "repo id", "x" * 129, ".hidden"])
def test_repo_isolation_rejects_unsafe_ids(settings, repo_id) -> None:
    with pytest.raises(InvalidRepoIdError):
        route_request("chat", "q", repo_id, "groq", settings)


def test_invalid_mode(settings) -> None:
    with pytest.raises(InvalidRequestModeError):
        route_request("refactor", "q", "r", "groq", settings)


@pytest.mark.parametrize("name", list(ProviderName))
def test_explicit_provider_routed(settings, name) -> None:
    assert route_request("chat", "q", "r", name.value, settings).providers == (name,)


def test_default_provider_is_groq(settings) -> None:
    req = AgentRequest(repo_id="r", query="q", mode=RequestMode.CHAT)
    d = route_request(req.mode, req.query, req.repo_id, req.provider, settings)
    assert d.providers == (ProviderName.GROQ,)


def test_invalid_provider(settings) -> None:
    with pytest.raises(InvalidProviderSelectionError):
        route_request("chat", "q", "r", "claude", settings)


def test_explicit_unconfigured_provider_is_not_substituted(fake_env) -> None:
    del fake_env["OPENAI_API_KEY"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingAPIKeyError):
        route_request("chat", "q", "r", "openai", s)
    del fake_env["GEMINI_MODEL"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingModelError):
        route_request("chat", "q", "r", "gemini", s)


def test_best_uses_configured_and_reports_skipped(fake_env) -> None:
    del fake_env["OPENAI_API_KEY"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    d = route_request("chat", "q", "r", "best", s)
    assert d.providers == (ProviderName.GEMINI, ProviderName.GROQ)
    assert list(d.skipped) == [ProviderName.OPENAI]
    assert "OPENAI_API_KEY" in d.skipped[ProviderName.OPENAI]


def test_best_without_providers() -> None:
    s = load_agent_settings(env_file=None, environ={})
    with pytest.raises(NoProviderAvailableError):
        route_request("chat", "q", "r", "best", s)


def test_router_node_in_langgraph(fake_env) -> None:
    del fake_env["GOOGLE_API_KEY"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    g = StateGraph(AgentState)
    g.add_node("router", make_router_node(s))
    g.add_edge(START, "router")
    g.add_edge("router", END)
    req = AgentRequest(repo_id="repo-1", query="Any SQL injection risk?",
                       mode=RequestMode.ANALYZE, provider=ProviderSelection.BEST)
    out = g.compile().invoke(initial_agent_state(req, s))
    assert out["task"] is TaskType.SECURITY_ANALYSIS
    assert "static_scan" in out["allowed_tools"]
    assert out["providers"] == (ProviderName.OPENAI, ProviderName.GROQ)
    assert [e.provider for e in out["provider_errors"]] == [ProviderName.GEMINI]
