"""Shared fixtures for agent tests. All credentials here are fake.

Configuration isolation
-----------------------
* Unit tests never see the real ``.env``: ``DEFAULT_ENV_FILE`` is pointed at
  an empty temporary file and every provider-related environment variable is
  removed for the duration of each test.
* A session guard fingerprints the real ``.env`` (hash + mtime, never
  printed) before the run and fails the session if any test changed it.
* Modules that set ``LIVE_TESTS = True`` (opt-in live API checks) are exempt
  from isolation, so they read the real credentials and nothing mocked.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.agent import llm_config
from app.agent.contracts import (
    AgentDependencies,
    GraphEdge,
    GraphNode,
    ImageData,
    ImageRef,
    Modality,
    RetrievedChunk,
)
from app.agent.llm_config import AgentSettings, load_agent_settings
from tests.agent.mocks import make_dependencies

FAKE_ENV: dict[str, str] = {
    "OPENAI_API_KEY": "sk-test-openai-000",
    "GOOGLE_API_KEY": "test-google-000",
    "GROQ_API_KEY": "gsk-test-groq-000",
    "OPENAI_MODEL": "openai-test-model",
    "GEMINI_MODEL": "gemini-test-model",
    "GROQ_MODEL": "groq-test-model",
}

REPO = "repo-1"
OTHER_REPO = "repo-2"


_CONFIG_VAR = re.compile(
    r"^(OPENAI|GOOGLE|GEMINI|GROQ)_|^AGENT_(MAX_REPAIR_ATTEMPTS|LLM_TIMEOUT_SECONDS)$"
)


def _fingerprint(path: Path) -> tuple[str, int] | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns


@pytest.fixture(scope="session", autouse=True)
def _real_env_file_untouched() -> Iterator[None]:
    """Fail the session if any test modified the real repository ``.env``."""
    before = _fingerprint(llm_config.REPO_ENV_FILE)
    yield
    assert _fingerprint(llm_config.REPO_ENV_FILE) == before, (
        "The repository .env was modified during the test session"
    )


@pytest.fixture(autouse=True)
def _isolated_config(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Give every unit test an empty .env and a clean provider environment."""
    if getattr(request.module, "LIVE_TESTS", False):
        return
    empty = tmp_path / "isolated.env"
    empty.touch()
    monkeypatch.setattr(llm_config, "DEFAULT_ENV_FILE", empty)
    for name in list(os.environ):
        if _CONFIG_VAR.match(name):
            monkeypatch.delenv(name)


@pytest.fixture
def fake_env() -> dict[str, str]:
    return dict(FAKE_ENV)


@pytest.fixture
def settings(fake_env: dict[str, str]) -> AgentSettings:
    """All three providers configured with fake keys and models."""
    return load_agent_settings(env_file=None, environ=fake_env)


@pytest.fixture
def deps() -> AgentDependencies:
    """In-memory dependencies with one small repo and one unrelated repo."""
    views = (
        "def login(request):\n"
        "    form = LoginForm()\n"
        "    return render(request, 'login.html')\n"
    )
    chunk = RetrievedChunk(
        chunk_id="c1", path="app/views.py", start_line=1, end_line=3,
        kind="function", modality=Modality.CODE, text=views, score=0.0, source="vector",
    )
    other = chunk.model_copy(update={"chunk_id": "x1", "path": "secret.py"})
    return make_dependencies(
        chunks={REPO: [chunk], OTHER_REPO: [other]},
        files={REPO: {"app/views.py": views}, OTHER_REPO: {"secret.py": views}},
        nodes={REPO: [
            GraphNode(node_id="url:/login", kind="url", name="/login"),
            GraphNode(node_id="app.views.login", kind="function", name="login",
                      path="app/views.py", start_line=1, end_line=3),
            GraphNode(node_id="tpl:login.html", kind="template", name="login.html"),
        ]},
        edges={REPO: [
            GraphEdge(source="url:/login", target="app.views.login", relation="routes_to"),
            GraphEdge(source="app.views.login", target="tpl:login.html", relation="renders"),
        ]},
        image_refs={REPO: [ImageRef(image_id="img1", path="docs/login.png",
                                    description="login page screenshot",
                                    linked_paths=("app/views.py",))]},
        image_blobs={REPO: {"img1": ImageData(image_id="img1", mime_type="image/png",
                                              content=b"\x89PNG")}},
    )


# --------------------------------------------------------------------------- #
# Real offline index (teammates' pipeline + stores) for tool and graph tests
# --------------------------------------------------------------------------- #
@pytest.fixture
def real_index(tmp_path, monkeypatch):
    """Ingest the mini-Oscar test repo with hash embeddings and no vision API calls."""
    import zipfile

    from app import config, stores
    from app.ingest import pipeline
    from app.ingest.embedder import HashEmbedder
    from tests.test_ingest import make_repo

    monkeypatch.setenv("GROQ_API_KEY", "")      # ingestion's vision step stays offline
    monkeypatch.setenv("VISION_MODEL", "")
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")
    config.get_settings.cache_clear()
    stores._cache.clear()
    repo = make_repo(tmp_path / "src")
    zpath = tmp_path / "repo.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for p in repo.rglob("*"):
            if p.is_file():
                zf.write(p, f"mini-oscar/{p.relative_to(repo).as_posix()}")
    manager = stores.WorkspaceManager(tmp_path / "ws")
    manifest = pipeline.ingest("oscar1", zip_path=zpath, manager=manager, embedder=HashEmbedder())
    assert manifest["status"] == "completed", manifest
    yield stores.get_index("oscar1", manager.root)
    config.get_settings.cache_clear()
