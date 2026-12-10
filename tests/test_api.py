"""Repository and agent routes, with fake pipeline/agent entry points standing in for teammates' modules."""
import io
import zipfile

import pytest

from app import services
from tests.conftest import register_and_login


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("app.py", "def hello():\n    return 1\n")
    return buf.getvalue()


def fake_pipeline(repo_id, source_type, source, workspace_dir, report):
    report("parsing", 0.5, "halfway")
    return {"files": 1, "chunks": 3}


def fake_agent(mode, repo_id, payload):
    return {
        "answer": f"{mode} answer",
        "citations": [{"path": "app.py", "start_line": 1, "end_line": 2}],
        "tests": "def test_x(): pass" if mode == "generate_tests" else None,
    }


@pytest.fixture
def modules_ready(monkeypatch):
    entry = {("app.ingest.pipeline", "run_pipeline"): fake_pipeline, ("app.agent.graph", "run_agent"): fake_agent}
    monkeypatch.setattr(services, "_entry_point", lambda module, name: entry[(module, name)])


def ingest_zip(client, headers) -> str:
    resp = client.post("/api/repository/ingest", headers=headers,
                       files={"file": ("repo.zip", _zip_bytes(), "application/zip")})
    assert resp.status_code == 202, resp.text
    return resp.json()["repo_id"]


# ---------------------------------------------------------------- ingest validation

@pytest.mark.parametrize("url", [
    "http://github.com/a/b",
    "file:///etc/passwd",
    "git@github.com:a/b.git",
    "https://user:pw@github.com/a/b",
    "https://localhost/a/b",
    "https://127.0.0.1/a/b",
    "https://10.0.0.5/a/b",
])
def test_ingest_rejects_unsafe_git_urls(client, auth_headers, url):
    assert client.post("/api/repository/ingest", headers=auth_headers, data={"git_url": url}).status_code == 422


def test_ingest_requires_exactly_one_source(client, auth_headers):
    assert client.post("/api/repository/ingest", headers=auth_headers, data={}).status_code == 422
    both = client.post("/api/repository/ingest", headers=auth_headers, data={"git_url": "https://github.com/a/b"},
                       files={"file": ("r.zip", _zip_bytes(), "application/zip")})
    assert both.status_code == 422


def test_ingest_rejects_non_zip_and_oversized(client, auth_headers):
    fake = client.post("/api/repository/ingest", headers=auth_headers,
                       files={"file": ("r.zip", b"not a zip", "application/zip")})
    assert fake.status_code == 422
    big = b"PK\x03\x04" + b"0" * (1024 * 1024 + 10)  # MAX_UPLOAD_MB=1 in tests
    assert client.post("/api/repository/ingest", headers=auth_headers,
                       files={"file": ("r.zip", big, "application/zip")}).status_code == 413


# ---------------------------------------------------------------- ingest + status

def _evil_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("x")
        info.filename = "../evil.py"
        zf.writestr(info, "x = 1\n")
    return buf.getvalue()


def ingest_evil_zip(client, headers) -> str:
    resp = client.post("/api/repository/ingest", headers=headers,
                       files={"file": ("repo.zip", _evil_zip_bytes(), "application/zip")})
    assert resp.status_code == 202, resp.text
    return resp.json()["repo_id"]


def test_ingest_zip_runs_real_pipeline(client, auth_headers):
    repo_id = ingest_zip(client, auth_headers)
    status = client.get(f"/api/repository/{repo_id}/status", headers=auth_headers).json()
    assert status["status"] == "completed", status
    assert status["metadata"]["files"] == 1 and status["metadata"]["chunks"] >= 1


def test_ingest_unsafe_zip_marks_failed(client, auth_headers):
    repo_id = ingest_evil_zip(client, auth_headers)
    status = client.get(f"/api/repository/{repo_id}/status", headers=auth_headers).json()
    assert status["status"] == "failed"
    assert "traversal" in status["error"].lower()


def test_ingest_git_url_completes(client, auth_headers, modules_ready):
    resp = client.post("/api/repository/ingest", headers=auth_headers, data={"git_url": "https://github.com/a/b"})
    assert resp.status_code == 202
    status = client.get(f"/api/repository/{resp.json()['repo_id']}/status", headers=auth_headers).json()
    assert status["status"] == "completed" and status["progress"] == 1.0
    assert status["metadata"] == {"files": 1, "chunks": 3}
    assert status["source_type"] == "git"


def test_status_is_private_to_owner(client, auth_headers, modules_ready):
    repo_id = ingest_zip(client, auth_headers)
    other = register_and_login(client, "other@example.com")
    assert client.get(f"/api/repository/{repo_id}/status", headers=other).status_code == 404
    assert client.get("/api/repository", headers=other).json() == []
    assert client.post("/api/chat", headers=other, json={"repo_id": repo_id, "question": "hi"}).status_code == 404


# ---------------------------------------------------------------- agent

def test_agent_endpoints(client, auth_headers, modules_ready):
    repo_id = ingest_zip(client, auth_headers)
    chat = client.post("/api/chat", headers=auth_headers, json={"repo_id": repo_id, "question": "What does hello do?"})
    assert chat.status_code == 200, chat.text
    body = chat.json()
    assert body["mode"] == "chat" and body["answer"] == "chat answer"
    assert body["citations"][0]["path"] == "app.py"

    analyze = client.post("/api/analyze", headers=auth_headers, json={"repo_id": repo_id, "focus": "security"})
    assert analyze.status_code == 200 and analyze.json()["mode"] == "analyze"

    tests = client.post("/api/generate-tests", headers=auth_headers, json={"repo_id": repo_id, "target_path": "app.py"})
    assert tests.status_code == 200 and tests.json()["extra"]["tests"] == "def test_x(): pass"

    results = client.get(f"/api/repository/{repo_id}/results", headers=auth_headers).json()
    assert [r["kind"] for r in results] == ["generate_tests", "analyze", "chat"]


def test_agent_requires_completed_repo(client, auth_headers):
    repo_id = ingest_evil_zip(client, auth_headers)  # unsafe archive -> failed
    resp = client.post("/api/chat", headers=auth_headers, json={"repo_id": repo_id, "question": "hi"})
    assert resp.status_code == 409


def test_agent_not_ready_returns_503(client, auth_headers, monkeypatch):
    monkeypatch.setattr(services, "_entry_point", lambda m, n: fake_pipeline if n == "run_pipeline"
                        else (_ for _ in ()).throw(services.ModuleNotReady("not yet")))
    repo_id = ingest_zip(client, auth_headers)
    resp = client.post("/api/chat", headers=auth_headers, json={"repo_id": repo_id, "question": "hi"})
    assert resp.status_code == 503


def test_agent_crash_returns_502(client, auth_headers, monkeypatch):
    def boom(*a):
        raise RuntimeError("llm down")
    monkeypatch.setattr(services, "_entry_point", lambda m, n: fake_pipeline if n == "run_pipeline" else boom)
    repo_id = ingest_zip(client, auth_headers)
    assert client.post("/api/chat", headers=auth_headers, json={"repo_id": repo_id, "question": "hi"}).status_code == 502
