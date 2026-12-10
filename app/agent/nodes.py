# Graph nodes: Router (mode + allowed tools), Investigator (Qwen 27B via Groq),
# Vision check, Verifier (citations resolve, line ranges valid), Final answer.
"""LangGraph nodes: Router, Investigator, tool-result collection, Vision Check,
Verifier (bounded repair), Response Evaluator and Final Answer.

The Router respects the mode chosen by the FastAPI endpoint, picks the prompt
task within that mode, restricts the read-only tools the Investigator may use,
and resolves which provider(s) will investigate.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict

from app.agent.contracts import (
    AgentResponse,
    Citation,
    Modality,
    ProviderName,
    ProviderSelection,
    RequestMode,
    RetrievedChunk,
    TaskType,
    ToolName,
)
from app.agent.llm_config import (
    AgentSettings,
    MissingAPIKeyError,
    MissingModelError,
    parse_provider_selection,
    redact_secrets,
    resolve_providers,
    resolve_vision_target,
)
from app.agent.prompts import (
    build_evaluator_prompt,
    build_investigator_prompt,
    build_repair_prompt,
    build_vision_prompt,
    wrap_untrusted,
)
from app.agent.state import (
    AgentState,
    CandidateResponse,
    CitationCheck,
    EvaluationScore,
    ProviderError,
    ProviderState,
    ToolCallRecord,
    VerificationResult,
    parse_request_mode,
)

__all__ = [
    "MAX_TOOL_ROUNDS",
    "MODE_TOOLS",
    "InvalidRepoIdError",
    "RouteDecision",
    "RunContext",
    "ToolNotAllowedError",
    "classify_task",
    "collect_tool_results",
    "ensure_tool_allowed",
    "heuristic_score",
    "make_answer_node",
    "make_evaluator_node",
    "make_investigator_node",
    "make_router_node",
    "make_verifier_node",
    "make_vision_node",
    "message_text",
    "parse_citations",
    "route_request",
    "validate_repo_id",
    "verify_citations",
]

# Read-only tools per mode. Static scan only where analysis needs it; image
# lookup is not useful for test generation.
MODE_TOOLS: dict[RequestMode, tuple[ToolName, ...]] = {
    RequestMode.CHAT: (
        ToolName.SEMANTIC_SEARCH, ToolName.KEYWORD_SEARCH, ToolName.GRAPH_TRAVERSE,
        ToolName.READ_FILE, ToolName.FIND_IMAGES,
    ),
    RequestMode.ANALYZE: (
        ToolName.SEMANTIC_SEARCH, ToolName.KEYWORD_SEARCH, ToolName.GRAPH_TRAVERSE,
        ToolName.READ_FILE, ToolName.FIND_IMAGES, ToolName.STATIC_SCAN,
    ),
    RequestMode.GENERATE_TESTS: (
        ToolName.SEMANTIC_SEARCH, ToolName.KEYWORD_SEARCH, ToolName.GRAPH_TRAVERSE,
        ToolName.READ_FILE,
    ),
}

_SECURITY = re.compile(
    r"\b(secur\w*|vulnerab\w*|exploit\w*|inject\w*|xss|csrf|auth\w*|secret\w*|password\w*|"
    r"bandit|cve|owasp|sanitiz\w*|unsafe)\b", re.IGNORECASE)
_BUG = re.compile(
    r"\b(bug\w*|error\w*|exception\w*|traceback|crash\w*|fail\w*|broken|fix\w*|"
    r"not working|wrong|issue\w*)\b", re.IGNORECASE)
_EXPLAIN = re.compile(
    r"\b(explain\w*|how does|how do|walk me through|what does|describe|purpose of)\b", re.IGNORECASE)
_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class InvalidRepoIdError(ValueError):
    """``repo_id`` could escape its per-repo store (path chars, empty, too long)."""


class ToolNotAllowedError(PermissionError):
    """The Investigator requested a tool the Router did not allow."""


class RouteDecision(BaseModel):
    """Router output."""

    model_config = ConfigDict(frozen=True)

    mode: RequestMode
    task: TaskType
    allowed_tools: tuple[ToolName, ...]
    providers: tuple[ProviderName, ...]
    skipped: dict[ProviderName, str] = {}


def classify_task(mode: RequestMode, query: str) -> TaskType:
    """Choose the prompt task inside the endpoint's mode (mode is never changed)."""
    if mode is RequestMode.GENERATE_TESTS:
        return TaskType.TEST_GENERATION
    if mode is RequestMode.ANALYZE:
        if _SECURITY.search(query):
            return TaskType.SECURITY_ANALYSIS
        if _BUG.search(query):
            return TaskType.BUG_INVESTIGATION
        return TaskType.CODE_QUALITY
    return TaskType.CODE_EXPLANATION if _EXPLAIN.search(query) else TaskType.QUESTION_ANSWERING


def validate_repo_id(repo_id: str) -> str:
    """Reject ids that could reach outside a per-repo store (isolation)."""
    if not _REPO_ID.fullmatch(repo_id or ""):
        raise InvalidRepoIdError("repo_id must be 1-128 chars of letters, digits, '-' or '_'")
    return repo_id


def ensure_tool_allowed(tool: str, allowed: tuple[str, ...] | tuple[ToolName, ...]) -> ToolName:
    """Guard for the ToolNode: refuse tools outside the Router's allow-list."""
    try:
        name = ToolName(tool)
    except ValueError:
        raise ToolNotAllowedError(f"Unknown tool '{tool}'") from None
    if name not in {ToolName(t) for t in allowed}:
        raise ToolNotAllowedError(f"Tool '{tool}' is not allowed for this request")
    return name


def route_request(
    mode: RequestMode | str,
    query: str,
    repo_id: str,
    selection: ProviderSelection | str,
    settings: AgentSettings,
    task: TaskType | None = None,
) -> RouteDecision:
    """Pure routing logic.

    Raises:
        InvalidRequestModeError, InvalidProviderSelectionError, InvalidRepoIdError.
        MissingAPIKeyError / MissingModelError: an explicitly selected provider is
            not configured (never silently substituted).
        NoProviderAvailableError: ``best`` with no configured provider.
    """
    mode = parse_request_mode(mode)
    validate_repo_id(repo_id)
    selection = parse_provider_selection(selection)
    providers = resolve_providers(selection, settings)
    skipped: dict[ProviderName, str] = {}
    if selection is ProviderSelection.BEST:
        for p in ProviderName:
            if p in providers:
                continue
            cfg = settings.provider(p)
            err = MissingAPIKeyError(p) if cfg.api_key is None else MissingModelError(p)
            skipped[p] = str(err)
    return RouteDecision(
        mode=mode,
        task=task or classify_task(mode, query),
        allowed_tools=MODE_TOOLS[mode],
        providers=providers,
        skipped=skipped,
    )


def make_router_node(settings: AgentSettings) -> Callable[[AgentState], dict[str, Any]]:
    """Build the LangGraph Router node bound to ``settings``.

    Configuration errors propagate so the API can return a clear 4xx; in
    ``best`` mode unconfigured providers are recorded as provider errors.
    """

    def router(state: AgentState) -> dict[str, Any]:
        decision = route_request(state["mode"], state["query"], state["repo_id"],
                                 state["provider_selection"], settings, state.get("task"))
        return {
            "mode": decision.mode,
            "task": decision.task,
            "allowed_tools": tuple(t.value for t in decision.allowed_tools),
            "providers": decision.providers,
            "provider_errors": [
                ProviderError(provider=p, stage="config", error_type="ProviderUnavailable",
                              message=msg)
                for p, msg in decision.skipped.items()
            ],
        }

    return router


# =========================================================================== #
# Investigation nodes (one isolated ProviderState per provider)
# =========================================================================== #
MAX_TOOL_ROUNDS = 6
MAX_MALFORMED_TOOL_RETRIES = 2
MAX_VISION_IMAGES = 2
MAX_IMAGE_BYTES = 5 * 1024 * 1024
IMAGE_SUFFIXES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                  ".gif": "image/gif", ".webp": "image/webp"}
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_NOT_A_DESCRIPTION = re.compile(r"<tool_call>|<function=|IMAGE NOT VISIBLE|\"tool_calls\"", re.I)
_CITATION = re.compile(r"\[([^\[\]\s:]+):(\d+)(?:\s*-\s*(\d+))?\]")


@dataclass
class RunContext:
    """Per-request dependencies shared by the nodes (never stored in graph state)."""

    settings: AgentSettings
    index: Any                                   # app.stores.RepoIndex for this repo only
    tools: list[BaseTool]
    chat_model: Callable[[ProviderName], BaseChatModel]
    vision_model: Callable[[ProviderName], BaseChatModel]
    model_cache: dict[tuple[str, ProviderName], BaseChatModel] = field(default_factory=dict)

    def chat(self, provider: ProviderName) -> BaseChatModel:
        key = ("chat", provider)
        if key not in self.model_cache:
            self.model_cache[key] = self.chat_model(provider)
        return self.model_cache[key]

    def vision(self, provider: ProviderName) -> BaseChatModel:
        key = ("vision", provider)
        if key not in self.model_cache:
            self.model_cache[key] = self.vision_model(provider)
        return self.model_cache[key]


def message_text(message: BaseMessage | None) -> str:
    """Plain text of a model reply (handles content blocks; drops <think> sections)."""
    if message is None:
        return ""
    content = message.content
    if isinstance(content, list):
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return _THINK.sub("", str(content)).strip()


def _last_ai(messages: Sequence[BaseMessage]) -> AIMessage | None:
    return next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)


def make_investigator_node(ctx: RunContext) -> Callable[[ProviderState], dict[str, Any]]:
    """Investigator: the provider's LLM plans and calls the allowed tools in a loop."""

    def investigator(state: ProviderState) -> dict[str, Any]:
        rounds = sum(1 for m in state["messages"] if isinstance(m, AIMessage) and m.tool_calls)
        system = SystemMessage(build_investigator_prompt(
            state["task"], state["allowed_tools"], state["repo_id"], state["target"]))
        model = ctx.chat(state["provider"])
        extra: list[BaseMessage] = []
        if rounds >= MAX_TOOL_ROUNDS or not ctx.tools:
            runnable: Any = model
            if rounds >= MAX_TOOL_ROUNDS:
                extra = [HumanMessage("Tool budget used up. Answer now using only the evidence above, "
                                      "with citations, or say 'Insufficient evidence'.")]
        else:
            runnable = model.bind_tools(ctx.tools)
        for attempt in range(MAX_MALFORMED_TOOL_RETRIES + 1):
            try:
                reply = runnable.invoke([system, *state["messages"], *extra])
                break
            except Exception as exc:
                # Groq rejects a malformed tool call with 400 tool_use_failed; the
                # next sample is usually fine. Anything else (auth, quota) is final.
                if "tool_use_failed" not in str(exc) or attempt == MAX_MALFORMED_TOOL_RETRIES:
                    raise
        return {"messages": [*extra, reply]}

    return investigator


def collect_tool_results(state: ProviderState) -> dict[str, Any]:
    """After the ToolNode: move tool artifacts into structured state and audit each call."""
    messages = state["messages"]
    ai_index = max(i for i, m in enumerate(messages) if isinstance(m, AIMessage))
    calls = {c["id"]: c for c in messages[ai_index].tool_calls}
    update: dict[str, list] = {"retrieved_chunks": [], "graph_results": [], "static_findings": [],
                               "tool_calls": []}
    for m in messages[ai_index + 1:]:
        if not isinstance(m, ToolMessage):
            continue
        art = m.artifact if isinstance(m.artifact, dict) else {}
        update["retrieved_chunks"] += list(art.get("chunks", []))
        update["static_findings"] += list(art.get("findings", []))
        if art.get("graph") is not None:
            update["graph_results"].append(art["graph"])
        call = calls.get(m.tool_call_id, {})
        failed = m.status == "error"
        update["tool_calls"].append(ToolCallRecord(
            call_id=m.tool_call_id, tool=str(m.name or call.get("name", "?")),
            args=dict(call.get("args", {})), ok=not failed,
            result_summary=str(m.content)[:200], error=str(m.content)[:300] if failed else None))
    return update


def _image_chunks(state: ProviderState) -> list[RetrievedChunk]:
    seen, out = set(), []
    for c in state["retrieved_chunks"]:
        if c.modality is Modality.IMAGE and c.path not in seen:
            seen.add(c.path)
            out.append(c)
    return out


def needs_vision(state: ProviderState) -> bool:
    """UI question with retrieved screenshots that have not been vision-checked yet."""
    return (
        ToolName.FIND_IMAGES.value in state["allowed_tools"]
        and bool(_image_chunks(state))
        and not state["vision_results"]
        and not any(e.stage == "vision" for e in state["errors"])
    )


def make_vision_node(ctx: RunContext) -> Callable[[ProviderState], dict[str, Any]]:
    """Vision Check: original screenshot + retrieved code, sent to an image-capable model."""
    from app.agent.state import VisionResult  # local: keeps the import list short

    def vision(state: ProviderState) -> dict[str, Any]:
        ws = ctx.index.workspace
        code = [(f"[{c.path}:{c.start_line}-{c.end_line}]", c.text[:1500])
                for c in state["retrieved_chunks"] if c.modality is not Modality.IMAGE][:3]
        results, errors = [], []
        try:
            target = resolve_vision_target(state["provider"], ctx.settings)
            v_provider, v_model = target.provider.value, target.model
        except Exception:  # injected test factories may not need a configured target
            v_provider, v_model = state["provider"].value, None
        for chunk in _image_chunks(state)[:MAX_VISION_IMAGES]:
            try:
                path = ws.resolve_source(chunk.path)
                mime = IMAGE_SUFFIXES.get(Path(chunk.path).suffix.lower())
                if mime is None or path.stat().st_size > MAX_IMAGE_BYTES:
                    raise ValueError(f"unsupported or oversized image: {chunk.path}")
                url = f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"
                prompt = build_vision_prompt(state["query"], chunk.path, code)
                reply = ctx.vision(state["provider"]).invoke([HumanMessage(content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": url}},
                ])])
                summary = message_text(reply)[:3000]
                if not summary or _NOT_A_DESCRIPTION.search(summary):
                    # never record a fabricated or non-visual reply as a visual observation
                    raise ValueError("vision model returned no usable image description")
                results.append(VisionResult(image_id=chunk.path, summary=summary,
                                            provider=v_provider, model=v_model))
            except Exception as exc:  # vision failure must not sink the answer
                errors.append(ProviderError.from_exception(state["provider"], "vision", exc, ctx.settings))
        update: dict[str, Any] = {"vision_results": results, "errors": errors}
        if results:
            notes = "\n\n".join(wrap_untrusted(r.summary, f"vision check of {r.image_id}") for r in results)
            update["messages"] = [HumanMessage(
                "Vision check results for the original screenshots:\n" + notes +
                "\nRevise your answer if needed; cite screenshots as [path:1-1] and code by line range.")]
        return update

    return vision


# --------------------------------------------------------------------------- #
# Verifier
# --------------------------------------------------------------------------- #
def parse_citations(text: str) -> list[tuple[str, int, int]]:
    """Extract unique ``[path:start-end]`` / ``[path:line]`` citations in order of appearance."""
    out: list[tuple[str, int, int]] = []
    for path, start, end in _CITATION.findall(text):
        if "/" not in path and "." not in path:
            continue  # e.g. "[note:1]" is not a file citation
        item = (path.strip(), int(start), int(end or start))
        if item not in out:
            out.append(item)
    return out


def _was_retrieved(path: str, start: int, end: int, evidence: Sequence[RetrievedChunk]) -> bool:
    """True if a tool actually returned (part of) the cited range during the investigation."""
    return any(c.path == path and c.start_line <= end and start <= c.end_line for c in evidence)


def verify_citations(
    text: str, workspace: Any, evidence: Sequence[RetrievedChunk] | None = None,
) -> tuple[list[Citation], VerificationResult]:
    """Check every citation resolves to a real file inside the repo with a valid line range.

    When ``evidence`` (the chunks the tools returned) is given, a citation must
    also overlap evidence the Investigator actually saw: existing files alone
    do not make an answer verified.

    Returns the valid citations and the full verdict. A draft with no
    citations passes only if it explicitly says "insufficient evidence".
    """
    checks: list[CitationCheck] = []
    valid: list[Citation] = []
    for path, start, end in parse_citations(text):
        is_image = Path(path).suffix.lower() in IMAGE_SUFFIXES
        modality = Modality.IMAGE if is_image else Modality.CODE
        cit = Citation(path=path, start_line=max(1, start), end_line=max(1, start, end), modality=modality)
        reason = None
        if start < 1 or end < start:
            reason = f"invalid line range {start}-{end}"
        elif not workspace.is_file(path):
            reason = "file not found in the repository"
        elif is_image:
            reason = None if (start, end) == (1, 1) else "cite screenshots as [path:1-1]"
        else:
            total = workspace.line_count(path)
            if end > total:
                reason = f"line range {start}-{end} exceeds file length ({total} lines)"
        if reason is None and evidence is not None and not _was_retrieved(path, start, end, evidence):
            reason = "these lines were never retrieved by a tool; read them with read_file before citing"
        checks.append(CitationCheck(citation=cit, valid=reason is None, reason=reason))
        if reason is None:
            valid.append(cit)
    honest_gap = "insufficient evidence" in text.lower()
    passed = all(c.valid for c in checks) and (bool(checks) or honest_gap)
    return valid, VerificationResult(passed=passed, checks=tuple(checks))


UNVERIFIED_NOTE = ("\n\n**Limitations:** some statements in this answer could not be verified "
                   "against the repository; unsupported citations were removed and marked [unverified].")


def qualify_answer(draft: str, result: VerificationResult) -> str:
    """Final draft after repairs ran out: mark every rejected citation and add a limitation note."""
    bad = {(c.citation.path, c.citation.start_line, c.citation.end_line) for c in result.checks if not c.valid}

    def swap(m: re.Match[str]) -> str:
        start = int(m.group(2))
        key = (m.group(1).strip(), max(1, start), max(1, start, int(m.group(3) or start)))
        return "[unverified]" if key in bad else m.group(0)

    text = _CITATION.sub(swap, draft) if bad else draft
    return text + UNVERIFIED_NOTE


def make_verifier_node(ctx: RunContext) -> Callable[[ProviderState], dict[str, Any]]:
    """Verifier: deterministic citation checks; bounded repair, then qualification."""

    def verifier(state: ProviderState) -> dict[str, Any]:
        draft = message_text(_last_ai(state["messages"]))
        valid, result = verify_citations(draft, ctx.index.workspace, state["retrieved_chunks"])
        update: dict[str, Any] = {"draft_answer": draft, "citations": valid, "verification": result}
        if not result.passed:
            if state["repair_attempts"] < state["max_repair_attempts"]:
                errors = list(result.errors) or [
                    "no citations: cite the evidence as [path:start-end] or say 'Insufficient evidence'"]
                update["messages"] = [HumanMessage(build_repair_prompt(errors))]
                update["repair_attempts"] = state["repair_attempts"] + 1
            elif draft:
                update["draft_answer"] = qualify_answer(draft, result)
        return update

    return verifier


# =========================================================================== #
# Request-level nodes
# =========================================================================== #
# Approved Best Response weights.
EVAL_WEIGHTS: dict[str, float] = {
    "correctness": 0.35,        # evidence-grounded correctness
    "citation_validity": 0.25,
    "relevance": 0.20,
    "completeness": 0.15,
    "clarity": 0.05,
}
_JUDGED = ("correctness", "relevance", "completeness", "clarity")
_WORD = re.compile(r"[a-z_][a-z0-9_]{2,}")
_STOP = {"the", "and", "for", "how", "what", "does", "this", "that", "with", "are", "from", "where",
         "which", "who", "why", "when", "into", "about", "repository", "code"}


def deterministic_criteria(c: CandidateResponse, query: str) -> dict[str, float]:
    """Per-criterion scores in [0, 1] from verification signals only (no LLM)."""
    if c.error is not None or not c.answer.strip():
        return dict.fromkeys(EVAL_WEIGHTS, 0.0)
    checks = c.verification.checks if c.verification else ()
    honest_gap = "insufficient evidence" in c.answer.lower()
    validity = (sum(ch.valid for ch in checks) / len(checks)) if checks else (0.5 if honest_gap else 0.0)
    terms = {w for w in _WORD.findall(query.lower()) if w not in _STOP}
    answer_words = set(_WORD.findall(c.answer.lower()))
    relevance = (len(terms & answer_words) / len(terms)) if terms else 0.5
    return {
        "correctness": 1.0 if c.verified and checks else validity * 0.5,
        "citation_validity": round(validity, 4),
        "relevance": round(relevance, 4),
        "completeness": 0.3 if honest_gap else min(len(c.citations), 3) / 3,
        "clarity": 1.0 if 40 <= len(c.answer) <= 8000 else 0.5,
    }


def weighted_total(criteria: dict[str, float]) -> float:
    return round(sum(EVAL_WEIGHTS[k] * criteria.get(k, 0.0) for k in EVAL_WEIGHTS), 4)


def heuristic_score(c: CandidateResponse, query: str = "") -> float:
    """Deterministic weighted score in [0, 1]."""
    return weighted_total(deterministic_criteria(c, query))


def _parse_judge(text: str) -> dict[str, dict[str, float]]:
    """Judge JSON -> {candidate_id: {criterion: score}}; unknown criteria are ignored."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    data = json.loads(match.group(0))
    out: dict[str, dict[str, float]] = {}
    for cid, crit in (data.get("scores") or {}).items():
        if not isinstance(crit, dict):
            continue
        vals = {k: max(0.0, min(1.0, float(v))) for k, v in crit.items()
                if k in _JUDGED and isinstance(v, (int, float))}
        if vals:
            out[str(cid)] = vals
    return out


def make_evaluator_node(ctx: RunContext) -> Callable[[AgentState], dict[str, Any]]:
    """Response evaluator: weighted criteria from deterministic verification signals,
    refined by an anonymised LLM judge when two or more candidates can be compared.

    Citation validity is always deterministic. For the judged criteria the
    deterministic and judge scores are averaged; correctness can never exceed
    what verification supports (an unverified answer is capped at 0.5).
    """

    def evaluator(state: AgentState) -> dict[str, Any]:
        cands = state["candidates"]
        base = {p: deterministic_criteria(c, state["query"]) for p, c in cands.items()}
        usable = [p for p, c in cands.items() if c.error is None and c.answer.strip()]
        judged: dict[ProviderName, dict[str, float]] = {}
        judge_error: ProviderError | None = None
        if len(usable) > 1:
            ids = {chr(ord("A") + i): p for i, p in enumerate(usable)}
            judge = ProviderName.GROQ if ProviderName.GROQ in usable else usable[0]
            try:
                prompt = build_evaluator_prompt(state["query"], [
                    (cid, cands[p].answer, cands[p].verified) for cid, p in ids.items()])
                reply = ctx.chat(judge).invoke([HumanMessage(prompt)])
                judged = {ids[cid]: v for cid, v in _parse_judge(message_text(reply)).items() if cid in ids}
            except Exception as exc:  # judge is optional; fall back to deterministic scores
                judge_error = ProviderError.from_exception(judge, "evaluate", exc, ctx.settings)
        scores = {}
        for p in cands:
            crit = dict(base[p])
            for k, v in judged.get(p, {}).items():
                merged = 0.5 * crit[k] + 0.5 * v
                if k == "correctness" and not cands[p].verified:
                    merged = min(merged, 0.5)
                crit[k] = round(merged, 4)
            comps = crit | {"judge_used": 1.0 if p in judged else 0.0}
            scores[p] = EvaluationScore(provider=p, total=weighted_total(crit), components=comps)
        update: dict[str, Any] = {"evaluation_scores": scores}
        if judge_error is not None:
            update["provider_errors"] = [judge_error]
        return update

    return evaluator


def make_answer_node(ctx: RunContext) -> Callable[[AgentState], dict[str, Any]]:
    """Final answer: the strongest candidate, with only verified citations."""

    def answer(state: AgentState) -> dict[str, Any]:
        scores = state["evaluation_scores"]
        errors = {e.provider.value: redact_secrets(f"{e.stage}: {e.error_type}: {e.message}", ctx.settings)
                  for e in state["provider_errors"] if e.stage != "evaluate"}
        usable = [p for p, c in state["candidates"].items() if c.answer.strip() and c.error is None]
        if not usable:
            return {"final_response": AgentResponse(
                repo_id=state["repo_id"], mode=state["mode"], provider=None,
                answer="No provider produced an answer. " + "; ".join(errors.values()),
                verified=False, provider_errors=errors)}
        best = max(usable, key=lambda p: (state["candidates"][p].verified,
                                          scores[p].total if p in scores else 0.0,
                                          -list(ProviderName).index(p)))
        cand = state["candidates"][best]
        return {"final_response": AgentResponse(
            repo_id=state["repo_id"], mode=state["mode"], provider=best, answer=cand.answer,
            citations=cand.citations, verified=cand.verified,
            evaluation_score=scores[best].total if best in scores else None,
            provider_errors=errors)}

    return answer
