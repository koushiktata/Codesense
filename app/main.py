"""FastAPI service: app factory, mounts routers, Swagger docs at /docs.

Run:  uvicorn app.main:app --reload
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app import db
from app.auth import router as auth_router
from app.config import get_settings
from app.routes import agent, repository

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    if len(settings.jwt_secret) < 32:
        raise RuntimeError("Set JWT_SECRET in .env to a random string of at least 32 characters")
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    settings.workspaces_dir.mkdir(parents=True, exist_ok=True)
    db.init_db()
    yield


app = FastAPI(
    title="CodeSense API",
    version="0.1.0",
    description="Multimodal agentic RAG assistant for software repositories. "
    "Log in with /api/auth/login (email as username), then use the Authorize button.",
    lifespan=lifespan,
)
app.include_router(auth_router)
app.include_router(repository.router)
app.include_router(agent.router)


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}
