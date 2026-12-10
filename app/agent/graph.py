# LangGraph wiring: state, Router -> Investigator <-> ToolNode, Vision check,
# Verifier (repair retry) -> Final answer.
"""LangGraph wiring of the CodeSense agent and the ``run_agent`` entry point.

Request graph (``AgentState``)::

    START -> router -> investigate (one isolated run per provider, via Send)
          -> evaluator -> answer -> END

Provider graph (``ProviderState``, one per provider)::

    START -> investigator --tool calls--> tools (ToolNode) -> collect -> investigator
                          --screenshots--> vision -> investigator
                          --final draft--> verifier --repair--> investigator
                                                    --done----> END

``app.services.run_agent`` calls :func:`run_agent` with the API payload; the
route stores the returned dict in SQLite and sends it to the UI.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Send

from app.agent.contracts import (
    AgentRequest,
    ConversationTurn,
    ProviderName,
    ProviderSelection,
    RequestMode,
    TaskType,
)
from app.agent.llm_config import (
    AgentSettings,
    ProviderConfigError,
    load_agent_settings,
    redact_secrets,
)
from app.agent.nodes import (
    EVAL_WEIGHTS,
    MODE_TOOLS,
    RunContext,
    collect_tool_results,
    make_answer_node,
    make_evaluator_node,
    make_investigator_node,
    make_router_node,
    make_verifier_node,
    make_vision_node,
    needs_vision,
)
from app.agent.providers import create_chat_model, create_vision_model
from app.agent.state import (
    AgentState,
    ProviderError,
    ProviderState,
    candidate_from_provider_state,
    initial_agent_state,
    initial_provider_state,
    parse_request_mode,
)
from app.agent.tools import build_tools

__all__ = ["build_agent_graph", "build_provider_graph", "request_from_payload", "run_agent"]

RECURSION_LIMIT = 60

# Deterministic, low-cost settings per provider. Groq's Qwen reasons before
# answering; its reasoning is hidden so it never reaches the answer.
_MODEL_OVERRIDES: dict[ProviderName, dict[str, Any]] = {
    ProviderName.OPENAI: {"temperature": 0},
    ProviderName.GEMINI: {},
    ProviderName.GROQ: {"temperature": 0, "reasoning_format": "hidden"},
}


def _overrides(provider: ProviderName, model: str) -> dict[str, Any]:
    """Provider settings adjusted for the model. Groq rejects ``reasoning_format`` for
    gpt-oss models, which already return their reasoning outside the answer text."""
    out = dict(_MODEL_OVERRIDES[provider])
    if provider is ProviderName.GROQ and model.startswith("openai/gpt-oss"):
        out.pop("reasoning_format", None)
    return out


def _vision_overrides(provider: ProviderName, settings: AgentSettings) -> dict[str, Any]:
    """Same deterministic settings as the chat model, for whichever provider runs the Vision Check."""
    from app.agent.llm_config import resolve_vision_target
    target = resolve_vision_target(provider, settings)
    return _overrides(target.provider, target.model)


_ANALYZE_FOCUS: dict[str, tuple[str, TaskType]] = {
    "security": ("security", TaskType.SECURITY_ANALYSIS),
    "quality": ("code quality", TaskType.CODE_QUALITY),
    "structure": ("structure and architecture", TaskType.CODE_EXPLANATION),
    "all": ("code quality, security and structure", TaskType.CODE_QUALITY),
}


# --------------------------------------------------------------------------- #
# Graphs
# --------------------------------------------------------------------------- #
def build_provider_graph(ctx: RunContext):
    """One provider's investigation: Investigator <-> ToolNode, Vision, Verifier."""

    def after_investigator(state: ProviderState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "vision" if needs_vision(state) else "verifier"

    def after_vision(state: ProviderState) -> str:
        return "investigator" if isinstance(state["messages"][-1], HumanMessage) else "verifier"

    def after_verifier(state: ProviderState) -> str:
        repair = isinstance(state["messages"][-1], HumanMessage) and not state["verification"].passed
        return "investigator" if repair else END

    g = StateGraph(ProviderState)
    g.add_node("investigator", make_investigator_node(ctx))
    g.add_node("tools", ToolNode(ctx.tools, handle_tool_errors=True))
    g.add_node("collect", collect_tool_results)
    g.add_node("vision", make_vision_node(ctx))
    g.add_node("verifier", make_verifier_node(ctx))
    g.add_edge(START, "investigator")
    g.add_conditional_edges("investigator", after_investigator, ["tools", "vision", "verifier"])
    g.add_edge("tools", "collect")
    g.add_edge("collect", "investigator")
    g.add_conditional_edges("vision", after_vision, ["investigator", "verifier"])
    g.add_conditional_edges("verifier", after_verifier, ["investigator", END])
    return g.compile()


def build_agent_graph(ctx: RunContext):
    """Request graph: Router -> isolated provider runs -> Response evaluator -> Final answer."""
    provider_graph = build_provider_graph(ctx)

    def fan_out(state: AgentState) -> list[Send]:
        return [Send("investigate", {"ps": initial_provider_state(state, p)}) for p in state["providers"]]

    def investigate(branch: dict[str, ProviderState]) -> dict[str, Any]:
        ps = branch["ps"]
        provider = ps["provider"]
        try:
            final = provider_graph.invoke(ps, {"recursion_limit": RECURSION_LIMIT})
        except Exception as exc:  # one provider failing never blocks the others
            return {"provider_errors": [ProviderError.from_exception(provider, "investigate", exc, ctx.settings)]}
        return {"candidates": {provider: candidate_from_provider_state(final)},
                "provider_errors": list(final["errors"])}

    g = StateGraph(AgentState)
    g.add_node("router", make_router_node(ctx.settings))
    g.add_node("investigate", investigate)
    g.add_node("evaluator", make_evaluator_node(ctx))
    g.add_node("answer", make_answer_node(ctx))
    g.add_edge(START, "router")
    g.add_conditional_edges("router", fan_out, ["investigate"])
    g.add_edge("investigate", "evaluator")
    g.add_edge("evaluator", "answer")
    g.add_edge("answer", END)
    return g.compile()


# --------------------------------------------------------------------------- #
# API entry point
# --------------------------------------------------------------------------- #
def request_from_payload(mode: str, repo_id: str, payload: dict[str, Any]) -> tuple[AgentRequest, TaskType | None]:
    """Map the FastAPI request body (app/schemas.py) to an AgentRequest and task hint."""
    request_mode = parse_request_mode(mode)
    provider = payload.get("provider") or ProviderSelection.GROQ
    history = tuple(ConversationTurn(role=h["role"], content=h["content"])
                    for h in payload.get("history") or [] if h.get("role") in ("user", "assistant"))
    task: TaskType | None = None
    target: str | None = None
    if request_mode is RequestMode.CHAT:
        query = str(payload.get("question") or payload.get("query") or "")
    elif request_mode is RequestMode.ANALYZE:
        focus_text, task = _ANALYZE_FOCUS.get(str(payload.get("focus") or "all"), _ANALYZE_FOCUS["all"])
        target = payload.get("path") or None
        query = str(payload.get("question") or
                    f"Analyze the {focus_text} of {target or 'the whole repository'}.")
    else:
        target = str(payload.get("target_path") or "")
        symbol = payload.get("symbol")
        framework = payload.get("framework") or "pytest"
        query = f"Generate {framework} tests for {f'{symbol} in ' if symbol else ''}{target}."
        target = f"{target}::{symbol}" if symbol else target
    return AgentRequest(repo_id=repo_id, query=query, mode=request_mode, provider=provider,
                        history=history, target=target), task


def _extract_code(answer: str) -> str | None:
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, re.DOTALL)
    return match.group(1).strip() if match else None


def _snippet(workspace: Any, path: str, start: int, end: int) -> str | None:
    try:
        rows = workspace.read_lines(path, start, min(end, start + 14))
    except Exception:
        return None  # images / unreadable files have no text snippet
    return "\n".join(t for _, t in rows)[:800]


def _verification_summary(cand: Any) -> dict[str, Any]:
    checks = cand.verification.checks if cand.verification else ()
    invalid = [f"{c.citation.path}:{c.citation.start_line}-{c.citation.end_line}: {c.reason}"
               for c in checks if not c.valid]
    if cand.verified:
        status = "verified" if checks else "insufficient_evidence"
    else:
        status = "partially_verified" if any(c.valid for c in checks) else "unverified"
    return {"status": status, "citations_checked": len(checks),
            "citations_valid": sum(c.valid for c in checks), "rejected": invalid[:10],
            "repair_attempts": cand.repair_attempts}


def _error_result(request: AgentRequest, message: str, errors: dict[str, str],
                  settings: AgentSettings) -> dict[str, Any]:
    """Structured, sanitised failure (e.g. the explicitly selected provider is unavailable)."""
    return {
        "answer": redact_secrets(message, settings),
        "citations": [],
        "status": "error",
        "provider_selection": request.provider.value,
        "provider": None,
        "model": None,
        "verified": False,
        "verification": {"status": "unverified"},
        "provider_errors": {k: redact_secrets(v, settings) for k, v in errors.items()},
        "limitations": ["No provider produced an answer; nothing was substituted for the selected provider."],
    }


def run_agent(
    mode: str,
    repo_id: str,
    payload: dict[str, Any],
    *,
    settings: AgentSettings | None = None,
    index: Any = None,
    chat_model_factory: Callable[[ProviderName], BaseChatModel] | None = None,
    vision_model_factory: Callable[[ProviderName], BaseChatModel] | None = None,
) -> dict[str, Any]:
    """Run the agent for one API request.

    Args:
        mode: ``chat``, ``analyze`` or ``generate_tests`` (as sent by app/routes/agent.py).
        repo_id: An ingested repository.
        payload: The validated request body. An optional ``provider`` key
            (openai / gemini / groq / best) selects the LLM; default groq.
        settings, index, chat_model_factory, vision_model_factory: injectable
            for tests; default to the real ``.env`` settings, store and providers.

    Returns:
        ``{"answer", "citations": [{path, start_line, end_line, snippet}], ...extra}``
        as expected by ``app.services.run_agent``. ``status`` is ``ok`` or
        ``error``; an unavailable provider yields a sanitised ``error`` result
        (never a silent substitution).

    Raises:
        app.stores.WorkspaceError / IndexNotReady: unknown or un-ingested repository.
    """
    settings = settings or load_agent_settings()
    request, task = request_from_payload(mode, repo_id, payload)
    if index is None:
        from app.stores import get_index  # heavy imports only when really used
        index = get_index(repo_id)
    ctx = RunContext(
        settings=settings,
        index=index,
        tools=build_tools(index, MODE_TOOLS[request.mode]),
        chat_model=chat_model_factory or (
            lambda p: create_chat_model(p, settings, **_overrides(p, settings.provider(p).model or ""))),
        vision_model=vision_model_factory or (lambda p: create_vision_model(p, settings, **_vision_overrides(p, settings))),
    )
    try:
        state = initial_agent_state(request, settings)
        state["task"] = task
        final = build_agent_graph(ctx).invoke(state, {"recursion_limit": RECURSION_LIMIT})
    except ProviderConfigError as exc:  # explicitly selected provider not configured
        return _error_result(request, f"The selected provider is unavailable: {exc}",
                             {request.provider.value: f"config: {type(exc).__name__}: {exc}"}, settings)

    response = final["final_response"]
    if response is None or response.provider is None:
        errs = response.provider_errors if response else {}
        return _error_result(request, response.answer if response else "The agent produced no response",
                             errs, settings)

    chosen = final["candidates"][response.provider]
    usable = [p for p, c in final["candidates"].items() if c.error is None and c.answer.strip()]
    failed = sorted({e.provider.value for e in final["provider_errors"]
                     if e.stage != "evaluate" and e.provider not in usable})
    participating = sorted({p.value for p in final["providers"]} | set(failed))
    scores = final["evaluation_scores"]
    limitations: list[str] = []
    if request.provider is ProviderSelection.BEST:
        if len(usable) < 2:
            limitations.append(f"Full comparison was not possible: only {len(usable)} provider(s) "
                               f"produced an answer ({', '.join(p.value for p in usable)}).")
        if not any(scores[p].components.get("judge_used") for p in usable if p in scores) and len(usable) > 1:
            limitations.append("LLM judge unavailable; candidates ranked on deterministic verification signals.")
        if not chosen.verified:
            limitations.append("No candidate passed citation verification; the best unverified answer is shown.")
    elif not chosen.verified:
        limitations.append("The answer did not fully pass citation verification.")
    if any(e.stage == "vision" for e in final["provider_errors"]):
        limitations.append("The Vision Check failed; screenshots were not analysed.")

    ws = index.workspace
    result: dict[str, Any] = {
        "answer": response.answer,
        "citations": [{"path": c.path, "start_line": c.start_line, "end_line": c.end_line,
                       "snippet": _snippet(ws, c.path, c.start_line, c.end_line)}
                      for c in response.citations],
        "status": "ok",
        "provider_selection": request.provider.value,
        "provider": response.provider.value,
        "model": settings.provider(response.provider).model,
        "verified": response.verified,
        "verification": _verification_summary(chosen),
        "task": final["task"].value if final.get("task") else None,
        "evaluation": {
            "participating_providers": participating,
            "successful_providers": sorted(p.value for p in usable),
            "failed_providers": failed,
            "selected_provider": response.provider.value,
            "selected_model": settings.provider(response.provider).model,
            "weights": dict(EVAL_WEIGHTS),
            "scores": {p.value: {"total": s.total, **s.components} for p, s in scores.items()},
        },
        "repair_attempts": chosen.repair_attempts,
        "provider_errors": response.provider_errors,
        "limitations": limitations,
    }
    if chosen.static_findings:
        result["findings"] = [f.model_dump() for f in chosen.static_findings]
    if chosen.vision_results:
        result["vision"] = [v.model_dump(include={"image_id", "summary", "provider", "model"})
                            for v in chosen.vision_results]
    if request.mode is RequestMode.GENERATE_TESTS:
        result["test_code"] = _extract_code(response.answer)
    return result
