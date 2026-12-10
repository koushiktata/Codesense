"""Environment settings. Values come from environment variables or `.env`; secrets are never hardcoded."""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MB = 1024 * 1024


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Auth
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    # Models (used by the ingestion pipeline and agent modules)
    groq_api_key: str = ""
    llm_model: str = ""
    vision_model: str = ""
    embedding_model: str = "all-MiniLM-L6-v2"

    # Storage and limits
    data_dir: Path = Path("./data")
    max_upload_mb: int = Field(100, gt=0)          # max compressed ZIP size

    # Repository fetch limits (ZIP and git clone)
    max_extracted_mb: int = Field(500, gt=0)       # max total uncompressed size
    max_repo_files: int = Field(20000, gt=0)       # max number of files
    max_compression_ratio: float = Field(100.0, gt=0)  # per-entry zip-bomb guard
    clone_timeout_seconds: int = Field(120, gt=0)

    # Ingestion
    max_parse_kb: int = Field(1024, gt=0)          # larger files are skipped by parsers
    max_vision_images: int = Field(20, ge=0)       # images sent to the vision model per ingest
    embedding_backend: str = "sentence-transformers"  # or "hash" (offline)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "codesense.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def workspaces_dir(self) -> Path:
        return self.data_dir / "workspaces"

    @property
    def workspace_root(self) -> Path:  # alias used by app.stores.workspace
        return self.workspaces_dir

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * MB

    @property
    def max_extracted_bytes(self) -> int:
        return self.max_extracted_mb * MB


def load_settings() -> Settings:
    """Uncached settings (fresh read of the environment)."""
    return Settings()


@lru_cache
def get_settings() -> Settings:
    return Settings()
