# Settings loaded from environment (.env): JWT secret/expiry, Groq key, model names, upload limits, data dir.
"""Application settings.

Values come from environment variables (optionally a ``.env`` file in the
working directory). Secrets are never hardcoded; they default to empty strings
and must be supplied by the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MB = 1024 * 1024


def _load_dotenv(path: Path) -> None:
    """Populate os.environ from a simple KEY=VALUE .env file (existing vars win)."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be positive, got {value}")
    return value


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be positive, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    # Auth / models
    jwt_secret: str
    jwt_expire_minutes: int
    groq_api_key: str
    llm_model: str
    vision_model: str
    embedding_model: str

    # Storage
    data_dir: Path

    # Fetch limits
    max_upload_mb: int            # max compressed ZIP size
    max_extracted_mb: int         # max total uncompressed size (ZIP or clone)
    max_repo_files: int           # max number of files (ZIP entries or cloned files)
    max_compression_ratio: float  # per-entry uncompressed/compressed ratio cap
    clone_timeout_seconds: int    # git clone wall-clock timeout

    # Ingestion
    max_parse_kb: int             # files larger than this are skipped by parsers
    max_vision_images: int        # images sent to the vision model per ingest
    embedding_backend: str        # "sentence-transformers" or "hash"

    @property
    def workspace_root(self) -> Path:
        return self.data_dir / "workspaces"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * MB

    @property
    def max_extracted_bytes(self) -> int:
        return self.max_extracted_mb * MB


def load_settings() -> Settings:
    """Build settings from the current environment (no caching)."""
    _load_dotenv(Path(".env"))
    return Settings(
        jwt_secret=os.environ.get("JWT_SECRET", ""),
        jwt_expire_minutes=_int("JWT_EXPIRE_MINUTES", 60),
        groq_api_key=os.environ.get("GROQ_API_KEY", ""),
        llm_model=os.environ.get("LLM_MODEL", ""),
        vision_model=os.environ.get("VISION_MODEL", ""),
        embedding_model=os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        data_dir=Path(os.environ.get("DATA_DIR", "./data")).resolve(),
        max_upload_mb=_int("MAX_UPLOAD_MB", 100),
        max_extracted_mb=_int("MAX_EXTRACTED_MB", 500),
        max_repo_files=_int("MAX_REPO_FILES", 20000),
        max_compression_ratio=_float("MAX_COMPRESSION_RATIO", 100.0),
        clone_timeout_seconds=_int("CLONE_TIMEOUT_SECONDS", 120),
        max_parse_kb=_int("MAX_PARSE_KB", 1024),
        max_vision_images=_int("MAX_VISION_IMAGES", 20),
        embedding_backend=os.environ.get("EMBEDDING_BACKEND", "sentence-transformers"),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide cached settings. Call ``get_settings.cache_clear()`` in tests."""
    return load_settings()
