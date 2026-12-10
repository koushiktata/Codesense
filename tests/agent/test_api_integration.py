"""FastAPI -> app.services -> LangGraph agent, end to end with mocked LLMs.

Uses the teammates' real app (JWT auth, SQLite, repository ownership, the real
ingestion pipeline via POST /api/repository/ingest, the real stores). Only the
LLMs are scripted, so no network or paid API call is made.
"""

from __future__ import annotations

import io
import zipfile

import pytest
from langchain_core.messages import AIMessage

from app.agent import graph
from app.agent.contracts import ProviderName
from app.schemas import ChatRequest
from tests.agent.mocks import ScriptedChatModel, tool_call
from tests.conftest import register_and_login

VIEWS = "src/oscar/apps/basket/views.py"


def _repo_zip(tmp_path) -> bytes:
    from tests.test_ingest import make_repo

    repo = make_repo(tmp_path / "src")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in repo.rglob("*"):
            if p.is_file():
                zf.write(p, f"mini-oscar/{p.relative_to(repo).as_posix()}")
    return buf.getvalue()


@pytest.fixture
def api(client, auth_headers, tmp_path, settings, monkeypatch):
    """Ingest the mini-Oscar repo through the API and route the agent to scripted models."""
    from app import stores

    stores._cache.clear()
    resp = client.post("/api/repository/ingest", headers=auth_headers,
                       files={"file": ("repo.zip", _repo_zip(tmp_path), "application/zip")})
    assert resp.status_code == 202, resp.text
    repo_id = resp.json()["repo_id"]
    status = client.get(f"/api/repository/{repo_id}/status", headers=auth_headers).json()
    assert status["status"] == "completed", status

    models: dict[ProviderName, ScriptedChatModel] = {}
    monkeypatch.setattr(graph, "load_agent_settings", lambda: settings)
    monkeypatch.setattr(graph, "create_chat_model", lambda p, s, **kw: models[p])
    monkeypatch.setattr(graph, "create_vision_model", lambda p, s, **kw: ScriptedChatModel())
    yield client, auth_headers, repo_id, models
    stores._cache.clear()


def _answer(*extra):
    return ScriptedChatModel(script=[
        tool_call("read_file", path=VIEWS, start_line=1, end_line=5), *extra,
        AIMessage(content=f"The basket view is defined in [{VIEWS}:1-5]."),
    ])


def test_chat_endpoint_runs_real_agent_and_persists(api) -> None:
    client, headers, repo_id, models = api
    models[ProviderName.GROQ] = _answer()
    resp = client.post("/api/chat", headers=headers, json={
        "repo_id": repo_id, "question": "Where is the basket view?",
        "history": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["mode"] == "chat" and VIEWS in body["answer"]
    assert body["citations"] == [{"path": VIEWS, "start_line": 1, "end_line": 5,
                                  "snippet": body["citations"][0]["snippet"]}]
    assert body["citations"][0]["snippet"]
    extra = body["extra"]
    assert extra["status"] == "ok" and extra["provider"] == "groq" and extra["verified"] is True
    assert extra["model"] == "groq-test-model" and extra["verification"]["status"] == "verified"
    assert extra["evaluation"]["selected_provider"] == "groq"
    # conversation history reached the investigator
    assert any("hello" in str(m.content) for m in models[ProviderName.GROQ].received[0])
    # persisted in SQLite by the route
    results = client.get(f"/api/repository/{repo_id}/results", headers=headers).json()
    assert results and results[0]["kind"] == "chat"


def test_analyze_endpoint_returns_structured_findings(api) -> None:
    client, headers, repo_id, models = api
    models[ProviderName.GROQ] = ScriptedChatModel(script=[
        tool_call("static_scan", call_id="s1", path="src"),
        tool_call("read_file", call_id="r1", path=VIEWS, start_line=1, end_line=5),
        AIMessage(content=f"Reviewed [{VIEWS}:1-5]; see the scanner findings."),
    ])
    resp = client.post("/api/analyze", headers=headers,
                       json={"repo_id": repo_id, "focus": "security", "path": "src"})
    assert resp.status_code == 200, resp.text
    extra = resp.json()["extra"]
    assert extra["task"] == "security_analysis" and extra["verified"]
    for f in extra.get("findings", []):
        assert {"tool", "rule_id", "path", "start_line", "severity", "message", "remediation"} <= set(f)


def test_generate_tests_endpoint_returns_test_code(api) -> None:
    client, headers, repo_id, models = api
    models[ProviderName.GROQ] = ScriptedChatModel(script=[
        tool_call("read_file", path=VIEWS, start_line=1, end_line=10),
        AIMessage(content=f"Based on [{VIEWS}:1-10]:\n```python\ndef test_basket():\n    assert True\n```"),
    ])
    resp = client.post("/api/generate-tests", headers=headers,
                       json={"repo_id": repo_id, "target_path": VIEWS, "framework": "pytest"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["mode"] == "generate_tests" and body["extra"]["test_code"].startswith("def test_basket")


def test_provider_field_forwarding(api) -> None:
    """Documents the app/schemas.py blocker: without a provider field the API always uses groq."""
    client, headers, repo_id, models = api
    for p in ProviderName:
        models[p] = _answer()
    resp = client.post("/api/chat", headers=headers,
                       json={"repo_id": repo_id, "question": "q", "provider": "gemini"})
    assert resp.status_code == 200, resp.text
    expected = "gemini" if "provider" in ChatRequest.model_fields else "groq"
    assert resp.json()["extra"]["provider_selection"] == expected


def test_provider_failure_returns_sanitised_error(api, settings) -> None:
    client, headers, repo_id, models = api
    key = settings.provider(ProviderName.GROQ).api_key.get_secret_value()
    models[ProviderName.GROQ] = ScriptedChatModel(fail=f"Error code: 401 invalid api key {key}")
    resp = client.post("/api/chat", headers=headers, json={"repo_id": repo_id, "question": "q"})
    assert resp.status_code == 200 and key not in resp.text
    assert resp.json()["extra"]["status"] == "error" and resp.json()["citations"] == []


def test_auth_and_ownership_are_enforced(api) -> None:
    client, _, repo_id, models = api
    models[ProviderName.GROQ] = _answer()
    body = {"repo_id": repo_id, "question": "q"}
    assert client.post("/api/chat", json=body).status_code == 401
    other = register_and_login(client, "other@example.com")
    assert client.post("/api/chat", headers=other, json=body).status_code in (403, 404)
    assert models[ProviderName.GROQ].received == []   # agent never ran for them
