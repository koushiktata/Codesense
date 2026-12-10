"""Agent routes, all backed by the shared LangGraph agent:
POST /api/chat            question answering over an ingested repository
POST /api/analyze         quality / security / structure analysis
POST /api/generate-tests  test generation for a file, function or class

Handlers are sync `def`, so FastAPI runs the (slow) agent in a worker thread.
"""
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app import db
from app.auth import get_current_user
from app.routes.repository import get_owned_repository
from app.schemas import AgentResponse, AnalyzeRequest, ChatRequest, GenerateTestsRequest
from app.services import ModuleNotReady, run_agent

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["agent"])


def _invoke(mode: str, body: BaseModel, user: dict) -> AgentResponse:
    repo = get_owned_repository(body.repo_id, user)
    if repo["status"] != "completed":
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"Repository is not ready (status: {repo['status']}); wait for ingestion to finish"
        )
    payload = body.model_dump()
    try:
        result = run_agent(mode, body.repo_id, payload)
    except ModuleNotReady as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"Agent is not available yet: {exc}")
    except Exception:
        log.exception("Agent failed (mode=%s, repo=%s)", mode, body.repo_id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "The agent failed to produce an answer; try again")

    result_id = db.save_result(body.repo_id, user["id"], mode, payload, result)
    return AgentResponse(result_id=result_id, repo_id=body.repo_id, mode=mode, **result)


@router.post("/chat", response_model=AgentResponse)
def chat(body: ChatRequest, user: dict = Depends(get_current_user)) -> AgentResponse:
    return _invoke("chat", body, user)


@router.post("/analyze", response_model=AgentResponse)
def analyze(body: AnalyzeRequest, user: dict = Depends(get_current_user)) -> AgentResponse:
    return _invoke("analyze", body, user)


@router.post("/generate-tests", response_model=AgentResponse)
def generate_tests(body: GenerateTestsRequest, user: dict = Depends(get_current_user)) -> AgentResponse:
    return _invoke("generate_tests", body, user)
