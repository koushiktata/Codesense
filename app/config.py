"""Environment settings. Values come from environment variables or `.env`; secrets are never hardcoded."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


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
    max_upload_mb: int = 100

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
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
