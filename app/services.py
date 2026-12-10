"""Integration layer between the API and the teammates' modules.

The API only depends on these two entry points; implement them in your module
and the routes pick them up automatically (no change needed here).

Ingestion (app/ingest/pipeline.py):

    def run_pipeline(repo_id: str, source_type: str, source: str,
                     workspace_dir: Path, report: ProgressFn) -> dict | None:
        '''source_type is "git" (source = https URL) or "zip" (source = path to the
        uploaded archive, not yet extracted). Call report(stage, progress, message)
        as work proceeds (progress in 0..1). Return metadata to store, e.g.
        {"branch": ..., "commit": ..., "files": 120, "chunks": 900}.
        Raise an exception to mark the ingestion as failed.'''

Agent (app/agent/graph.py):

    def run_agent(mode: str, repo_id: str, payload: dict) -> dict:
        '''mode is "chat", "analyze" or "generate_tests"; payload is the request
        body (see app/schemas.py). Return {"answer": str, "citations": [{"path",
        "start_line", "end_line", "snippet"}], ...}. Any other keys are returned
        to the client under "extra".'''
"""
import importlib
import logging
from pathlib import Path
from typing import Any, Callable, Protocol

from app import db
from app.config import get_settings

log = logging.getLogger(__name__)


class ProgressFn(Protocol):
    def __call__(self, stage: str, progress: float, message: str | None = None) -> None: ...


class ModuleNotReady(RuntimeError):
    """A teammate module does not expose its entry point yet."""


def _entry_point(module: str, name: str) -> Callable[..., Any]:
    try:
        fn = getattr(importlib.import_module(module), name, None)
    except ImportError as exc:
        raise ModuleNotReady(f"{module} could not be imported: {exc}") from exc
    if not callable(fn):
        raise ModuleNotReady(f"{module}.{name} is not implemented yet")
    return fn


def workspace_dir(repo_id: str) -> Path:
    return get_settings().workspaces_dir / repo_id


# ---------------------------------------------------------------- ingestion

def run_ingestion(repo_id: str, source_type: str, source: str) -> None:
    """Background task: run the pipeline and record status in SQLite. Never raises."""
    def report(stage: str, progress: float, message: str | None = None) -> None:
        db.update_repository_status(repo_id, status="running", stage=stage, progress=progress, message=message)

    db.update_repository_status(repo_id, status="running", stage="starting", progress=0.0, message="Ingestion started")
    try:
        run_pipeline = _entry_point("app.ingest.pipeline", "run_pipeline")
        target = workspace_dir(repo_id)
        target.mkdir(parents=True, exist_ok=True)
        metadata = run_pipeline(repo_id, source_type, source, target, report)
    except Exception as exc:  # the pipeline's failure is the repository's status, not a server crash
        log.exception("Ingestion failed for %s", repo_id)
        db.update_repository_status(
            repo_id, status="failed", stage="failed", message="Ingestion failed", error=str(exc)[:2000]
        )
        return
    db.update_repository_status(
        repo_id,
        status="completed",
        stage="done",
        progress=1.0,
        message="Ingestion completed",
        metadata=metadata if isinstance(metadata, dict) else None,
    )


# ---------------------------------------------------------------- agent

def run_agent(mode: str, repo_id: str, payload: dict) -> dict:
    """Call the LangGraph agent and normalise its output to {answer, citations, extra}."""
    agent = _entry_point("app.agent.graph", "run_agent")
    raw = agent(mode, repo_id, payload)
    if not isinstance(raw, dict) or "answer" not in raw:
        raise RuntimeError("Agent returned an unexpected result (expected a dict with 'answer')")
    extra = {k: v for k, v in raw.items() if k not in ("answer", "citations")}
    return {"answer": str(raw["answer"]), "citations": list(raw.get("citations") or []), "extra": extra}
