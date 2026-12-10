"""Pydantic request/response models for the API."""
import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------------------------------------------------------------- auth

class UserCreate(BaseModel):
    email: str = Field(max_length=254, examples=["dev@example.com"])
    password: str = Field(min_length=8, examples=["a-long-password"])

    @field_validator("email")
    @classmethod
    def _valid_email(cls, v: str) -> str:
        v = v.strip().lower()
        if not _EMAIL_RE.match(v):
            raise ValueError("Invalid email address")
        return v

    @field_validator("password")
    @classmethod
    def _bcrypt_limit(cls, v: str) -> str:
        # bcrypt only uses the first 72 bytes; reject longer passwords instead of truncating silently.
        if len(v.encode("utf-8")) > 72:
            raise ValueError("Password must be at most 72 bytes")
        return v


class UserOut(BaseModel):
    id: int
    email: str
    created_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Lifetime in seconds")


# ---------------------------------------------------------------- repository

RepoStatusValue = Literal["queued", "running", "completed", "failed"]


class IngestResponse(BaseModel):
    repo_id: str
    status: RepoStatusValue


class RepoStatus(BaseModel):
    repo_id: str
    source_type: Literal["git", "zip"]
    source: str
    status: RepoStatusValue
    stage: str | None = None
    progress: float = Field(ge=0, le=1)
    message: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = {}
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------- agent

class Citation(BaseModel):
    model_config = ConfigDict(extra="allow")

    path: str
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    snippet: str | None = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


Provider = Literal["groq", "openai", "gemini", "best"]
_PROVIDER_DOC = "LLM provider: groq, openai, gemini, or best (run every configured provider, keep the best answer)"


class ChatRequest(BaseModel):
    repo_id: str
    question: str = Field(min_length=1, max_length=4_000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    provider: Provider = Field("groq", description=_PROVIDER_DOC)


class AnalyzeRequest(BaseModel):
    repo_id: str
    provider: Provider = Field("groq", description=_PROVIDER_DOC)
    focus: Literal["quality", "security", "structure", "all"] = "all"
    path: str | None = Field(default=None, max_length=1_000, description="Optional file or folder to limit the analysis to")


class GenerateTestsRequest(BaseModel):
    repo_id: str
    provider: Provider = Field("groq", description=_PROVIDER_DOC)
    target_path: str = Field(min_length=1, max_length=1_000, description="File to generate tests for")
    symbol: str | None = Field(default=None, max_length=200, description="Optional function or class name")
    framework: Literal["pytest", "unittest"] = "pytest"


class AgentResponse(BaseModel):
    result_id: int
    repo_id: str
    mode: Literal["chat", "analyze", "generate_tests"]
    answer: str
    citations: list[Citation] = []
    extra: dict[str, Any] = Field(default_factory=dict, description="Mode-specific output, e.g. findings or generated test code")
