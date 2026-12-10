"""Auth: hashing, token expiry, protected endpoints return 401."""
import pytest

from app.auth import create_access_token, hash_password, verify_password
from tests.conftest import register_and_login

PROTECTED = [
    ("GET", "/api/auth/me"),
    ("POST", "/api/auth/logout"),
    ("GET", "/api/repository"),
    ("GET", "/api/repository/abc/status"),
    ("POST", "/api/repository/ingest"),
    ("POST", "/api/chat"),
    ("POST", "/api/analyze"),
    ("POST", "/api/generate-tests"),
]


def test_password_hashing():
    h = hash_password("password123")
    assert h != "password123"
    assert verify_password("password123", h)
    assert not verify_password("wrong-password", h)
    assert not verify_password("password123", "not-a-bcrypt-hash")


def test_register_login_me(client):
    headers = register_and_login(client, "Alice@Example.com")
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"
    assert "password_hash" not in me.json()


def test_duplicate_register_rejected(client):
    body = {"email": "a@example.com", "password": "password123"}
    assert client.post("/api/auth/register", json=body).status_code == 201
    assert client.post("/api/auth/register", json=body).status_code == 409


@pytest.mark.parametrize("body", [
    {"email": "not-an-email", "password": "password123"},
    {"email": "a@example.com", "password": "short"},
    {"email": "a@example.com", "password": "x" * 73},
])
def test_register_validation(client, body):
    assert client.post("/api/auth/register", json=body).status_code == 422


def test_wrong_password_and_unknown_user(client):
    register_and_login(client, "a@example.com", "password123")
    assert client.post("/api/auth/login", data={"username": "a@example.com", "password": "nope-nope"}).status_code == 401
    assert client.post("/api/auth/login", data={"username": "b@example.com", "password": "password123"}).status_code == 401


@pytest.mark.parametrize("method,path", PROTECTED)
def test_protected_endpoints_require_token(client, method, path):
    assert client.request(method, path).status_code == 401
    bad = {"Authorization": "Bearer not.a.jwt"}
    assert client.request(method, path, headers=bad).status_code == 401


def test_expired_token_rejected(client):
    register_and_login(client, "a@example.com")
    token, _ = create_access_token(1, expires_minutes=-1)
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_logout_revokes_token(client, auth_headers):
    assert client.get("/api/auth/me", headers=auth_headers).status_code == 200
    assert client.post("/api/auth/logout", headers=auth_headers).status_code == 204
    assert client.get("/api/auth/me", headers=auth_headers).status_code == 401
