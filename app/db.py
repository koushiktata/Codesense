"""SQLite store: users, repository ingestion status, saved agent results, revoked tokens.

Each call opens its own connection, so the module is safe to use from request
handlers and from the ingestion background task at the same time.
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Generator

from app.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repositories (
    repo_id     TEXT PRIMARY KEY,
    owner_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    source_type TEXT NOT NULL CHECK (source_type IN ('git', 'zip')),
    source      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'queued',
    stage       TEXT,
    progress    REAL NOT NULL DEFAULT 0,
    message     TEXT,
    error       TEXT,
    metadata    TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_repositories_owner ON repositories(owner_id);

CREATE TABLE IF NOT EXISTS results (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id    TEXT NOT NULL REFERENCES repositories(repo_id) ON DELETE CASCADE,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL,
    request    TEXT NOT NULL,
    response   TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_results_repo ON results(repo_id);

CREATE TABLE IF NOT EXISTS revoked_tokens (
    jti        TEXT PRIMARY KEY,
    expires_at TEXT NOT NULL
);
"""

REPO_STATUSES = ("queued", "running", "completed", "failed")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect() -> Generator[sqlite3.Connection, None, None]:
    settings = get_settings()
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------- users

def create_user(email: str, password_hash: str) -> dict:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
            (email, password_hash, _now()),
        )
        user_id = cur.lastrowid
    return get_user_by_id(user_id)


def get_user_by_email(email: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------- repositories

def _repo_row(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    repo = dict(row)
    repo["metadata"] = json.loads(repo["metadata"] or "{}")
    return repo


def create_repository(repo_id: str, owner_id: int, source_type: str, source: str) -> dict:
    now = _now()
    with connect() as conn:
        conn.execute(
            "INSERT INTO repositories (repo_id, owner_id, source_type, source, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 'queued', ?, ?)",
            (repo_id, owner_id, source_type, source, now, now),
        )
    return get_repository(repo_id)


def get_repository(repo_id: str) -> dict | None:
    with connect() as conn:
        row = conn.execute("SELECT * FROM repositories WHERE repo_id = ?", (repo_id,)).fetchone()
    return _repo_row(row)


def list_repositories(owner_id: int) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM repositories WHERE owner_id = ? ORDER BY created_at DESC", (owner_id,)
        ).fetchall()
    return [_repo_row(r) for r in rows]


def update_repository_status(
    repo_id: str,
    *,
    status: str | None = None,
    stage: str | None = None,
    progress: float | None = None,
    message: str | None = None,
    error: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Update ingestion status. Only the fields passed are changed; `metadata` is merged."""
    if status is not None and status not in REPO_STATUSES:
        raise ValueError(f"Unknown status {status!r}")
    fields: dict[str, Any] = {"status": status, "stage": stage, "message": message, "error": error}
    if progress is not None:
        fields["progress"] = max(0.0, min(1.0, float(progress)))
    sets = {k: v for k, v in fields.items() if v is not None}
    with connect() as conn:
        if metadata:
            row = conn.execute("SELECT metadata FROM repositories WHERE repo_id = ?", (repo_id,)).fetchone()
            merged = {**json.loads(row["metadata"] if row else "{}"), **metadata}
            sets["metadata"] = json.dumps(merged)
        sets["updated_at"] = _now()
        assignments = ", ".join(f"{col} = ?" for col in sets)
        conn.execute(f"UPDATE repositories SET {assignments} WHERE repo_id = ?", (*sets.values(), repo_id))


# ---------------------------------------------------------------- results

def save_result(repo_id: str, user_id: int, kind: str, request: dict, response: dict) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO results (repo_id, user_id, kind, request, response, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (repo_id, user_id, kind, json.dumps(request), json.dumps(response), _now()),
        )
        return cur.lastrowid


def list_results(repo_id: str, user_id: int, limit: int = 50) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM results WHERE repo_id = ? AND user_id = ? ORDER BY id DESC LIMIT ?",
            (repo_id, user_id, limit),
        ).fetchall()
    out = []
    for r in rows:
        item = dict(r)
        item["request"] = json.loads(item["request"])
        item["response"] = json.loads(item["response"])
        out.append(item)
    return out


# ---------------------------------------------------------------- revoked tokens (logout)

def revoke_token(jti: str, expires_at: datetime) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (_now(),))
        conn.execute(
            "INSERT OR IGNORE INTO revoked_tokens (jti, expires_at) VALUES (?, ?)",
            (jti, expires_at.astimezone(timezone.utc).isoformat()),
        )


def is_token_revoked(jti: str) -> bool:
    with connect() as conn:
        row = conn.execute("SELECT 1 FROM revoked_tokens WHERE jti = ?", (jti,)).fetchone()
    return row is not None
