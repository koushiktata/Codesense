import pytest
from fastapi.testclient import TestClient

from app.config import get_settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    """App client with an isolated data dir and a test JWT secret."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JWT_SECRET", "test-secret-" + "x" * 40)
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("EMBEDDING_BACKEND", "hash")  # no model download in API tests
    monkeypatch.setenv("GROQ_API_KEY", "")
    get_settings.cache_clear()
    from app.main import app

    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


def register_and_login(client: TestClient, email: str = "dev@example.com", password: str = "password123") -> dict:
    client.post("/api/auth/register", json={"email": email, "password": password})
    resp = client.post("/api/auth/login", data={"username": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.fixture
def auth_headers(client) -> dict:
    return register_and_login(client)
