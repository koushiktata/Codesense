"""End-to-end agent runs: real index + real LangGraph + scripted (mocked) LLMs.

No network: every model is a ``ScriptedChatModel``. The repository index is
built by the teammates' real ingestion pipeline (see ``real_index``).
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agent.contracts import ProviderName
from app.agent.graph import request_from_payload, run_agent
from app.agent.llm_config import load_agent_settings
from app.agent.nodes import EVAL_WEIGHTS
from tests.agent.mocks import ScriptedChatModel, tool_call

VIEWS = "src/oscar/apps/basket/views.py"
SHOT = "docs/screenshots/basket_voucher_code.png"


def _run(index, settings, mode, payload, models, vision=None):
    return run_agent(mode, "oscar1", payload, settings=settings, index=index,
                     chat_model_factory=lambda p: models[p],
                     vision_model_factory=lambda p: vision or ScriptedChatModel())


def _read(call_id="r1", start=1, end=10):
    return tool_call("read_file", call_id=call_id, path=VIEWS, start_line=start, end_line=end)


def test_chat_happy_path(real_index, settings) -> None:
    groq = ScriptedChatModel(script=[
        tool_call("semantic_search", query="basket view"),
        tool_call("read_file", call_id="c2", path=VIEWS, start_line=1, end_line=5),
        AIMessage(content=f"The basket view lives in [{VIEWS}:1-5].\n\nCitations:\n[{VIEWS}:1-5]"),
    ])
    out = _run(real_index, settings, "chat", {"question": "Where is the basket view?"},
               {ProviderName.GROQ: groq})
    assert out["status"] == "ok" and out["provider"] == "groq" and out["verified"] is True
    assert out["model"] == "groq-test-model" and out["provider_selection"] == "groq"
    assert out["verification"]["status"] == "verified"
    assert out["citations"][0]["path"] == VIEWS and out["citations"][0]["snippet"]
    assert out["task"] == "question_answering" and out["repair_attempts"] == 0
    assert set(groq.bound_tools) == {"semantic_search", "keyword_search", "graph_traverse",
                                     "read_file", "find_images"}
    assert "Repository id: oscar1" in groq.received[0][0].content  # system prompt


def test_history_reaches_investigator(real_index, settings) -> None:
    groq = ScriptedChatModel(script=[AIMessage(content="Insufficient evidence.")])
    _run(real_index, settings, "chat", {"question": "and the template?", "history": [
        {"role": "user", "content": "where is the basket view?"},
        {"role": "assistant", "content": "in views.py"}]}, {ProviderName.GROQ: groq})
    texts = [str(m.content) for m in groq.received[0]]
    assert any("where is the basket view?" in t for t in texts) and any("in views.py" in t for t in texts)


def test_repair_loop_fixes_bad_citation(real_index, settings) -> None:
    groq = ScriptedChatModel(script=[
        _read(),
        AIMessage(content=f"See [{VIEWS}:1-999]."),
        AIMessage(content=f"See [{VIEWS}:1-10]."),
    ])
    out = _run(real_index, settings, "chat", {"question": "q"}, {ProviderName.GROQ: groq})
    assert out["verified"] and out["repair_attempts"] == 1
    assert "exceeds file length (32 lines)" in groq.received[2][-1].content


def test_citation_to_unread_lines_is_rejected(real_index, settings) -> None:
    """Existing file + valid range is not enough: the lines must have been retrieved."""
    groq = ScriptedChatModel(script=[AIMessage(content=f"See [{VIEWS}:20-25].") for _ in range(3)])
    out = _run(real_index, settings, "chat", {"question": "q"}, {ProviderName.GROQ: groq})
    assert out["verified"] is False and out["citations"] == []
    assert "never retrieved" in groq.received[1][-1].content


def test_repair_limit_qualifies_unsupported_claims(real_index, settings) -> None:
    groq = ScriptedChatModel(script=[AIMessage(content="See [nope.py:1-2].") for _ in range(4)])
    out = _run(real_index, settings, "chat", {"question": "q"}, {ProviderName.GROQ: groq})
    assert out["verified"] is False and out["citations"] == []
    assert out["repair_attempts"] == settings.max_repair_attempts
    assert "[nope.py:1-2]" not in out["answer"] and "[unverified]" in out["answer"]
    assert "Limitations" in out["answer"] and out["verification"]["status"] == "unverified"
    assert out["limitations"]


def test_disallowed_tool_is_refused(real_index, settings) -> None:
    groq = ScriptedChatModel(script=[
        tool_call("static_scan", path="src"),                    # not allowed in chat
        AIMessage(content="Insufficient evidence."),
    ])
    out = _run(real_index, settings, "chat", {"question": "scan it"}, {ProviderName.GROQ: groq})
    tool_msgs = [m for m in groq.received[1] if isinstance(m, ToolMessage)]
    assert tool_msgs and tool_msgs[0].status == "error"
    assert "findings" not in out


def test_analyze_security_runs_static_scan(real_index, settings) -> None:
    groq = ScriptedChatModel(script=[
        tool_call("static_scan", path="src"),
        _read("r2"),
        AIMessage(content=f"No high-severity issues; reviewed [{VIEWS}:1-10]."),
    ])
    out = _run(real_index, settings, "analyze", {"focus": "security", "path": "src"},
               {ProviderName.GROQ: groq})
    assert out["task"] == "security_analysis" and out["verified"]
    assert "static_scan" in groq.bound_tools and isinstance(out.get("findings", []), list)
    for f in out.get("findings", []):
        assert {"path", "start_line", "rule_id", "severity", "message", "remediation"} <= set(f)


def test_generate_tests_extracts_code(real_index, settings) -> None:
    code = "def test_view():\n    assert True"
    groq = ScriptedChatModel(script=[_read(), AIMessage(
        content=f"Tests for [{VIEWS}:1-10]:\n```python\n{code}\n```")])
    out = _run(real_index, settings, "generate_tests",
               {"target_path": VIEWS, "symbol": "BasketView", "framework": "pytest"},
               {ProviderName.GROQ: groq})
    assert out["test_code"] == code and out["task"] == "test_generation" and out["verified"]
    assert "static_scan" not in groq.bound_tools and "find_images" not in groq.bound_tools


def test_vision_check_runs_for_screenshots(real_index, settings) -> None:
    groq = ScriptedChatModel(script=[
        tool_call("find_images", query="voucher screenshot"),
        _read("r2", 1, 5),
        AIMessage(content=f"The screenshot [{SHOT}:1-1] shows the voucher form."),
        AIMessage(content=f"Confirmed by vision: [{SHOT}:1-1] matches [{VIEWS}:1-5]."),
    ])
    vision = ScriptedChatModel(script=[AIMessage(content="A voucher code input and Apply button.")])
    out = _run(real_index, settings, "chat", {"question": "What does the voucher screen show?"},
               {ProviderName.GROQ: groq}, vision=vision)
    v = out["vision"][0]
    assert v["image_id"] == SHOT and "Apply button" in v["summary"]
    assert v["provider"] == "groq" and v["model"] == "groq-test-model"
    image_part = vision.received[0][0].content[1]
    assert image_part["image_url"]["url"].startswith("data:image/png;base64,")
    assert out["verified"]


def test_vision_failure_keeps_answer(real_index, settings) -> None:
    groq = ScriptedChatModel(script=[
        tool_call("find_images", query="voucher screenshot"),
        AIMessage(content=f"The screenshot is [{SHOT}:1-1]."),
    ])
    out = _run(real_index, settings, "chat", {"question": "voucher screen?"},
               {ProviderName.GROQ: groq}, vision=ScriptedChatModel(fail="vision down"))
    assert out["status"] == "ok" and out["verified"] and "vision" not in out
    assert any("Vision Check failed" in x for x in out["limitations"])


def test_best_mode_isolated_with_failing_provider(real_index, settings) -> None:
    models = {
        ProviderName.OPENAI: ScriptedChatModel(fail="429 insufficient_quota"),
        ProviderName.GEMINI: ScriptedChatModel(script=[AIMessage(content="Insufficient evidence.")]),
        ProviderName.GROQ: ScriptedChatModel(script=[
            _read(),
            AIMessage(content=f"The basket view is in [{VIEWS}:1-5]."),
            AIMessage(content='{"scores": {"A": {"correctness": 0.4, "relevance": 0.3}, '
                              '"B": {"correctness": 0.9, "relevance": 0.9, "completeness": 0.8, '
                              '"clarity": 0.9}}}'),
        ]),
    }
    out = _run(real_index, settings, "chat", {"question": "where is the basket view", "provider": "best"},
               models)
    ev = out["evaluation"]
    assert out["provider"] == "groq" and out["verified"]
    assert ev["participating_providers"] == ["gemini", "groq", "openai"]
    assert ev["successful_providers"] == ["gemini", "groq"] and ev["failed_providers"] == ["openai"]
    assert ev["selected_provider"] == "groq" and ev["selected_model"] == "groq-test-model"
    assert set(ev["scores"]) == {"gemini", "groq"} and ev["scores"]["groq"]["judge_used"] == 1.0
    assert ev["scores"]["groq"]["total"] > ev["scores"]["gemini"]["total"]
    assert "openai" in out["provider_errors"] and "429" in out["provider_errors"]["openai"]
    # isolation: Gemini never saw Groq's messages or evidence
    assert not any("basket view is in" in str(m.content) or isinstance(m, ToolMessage)
                   for call in models[ProviderName.GEMINI].received for m in call)


def test_best_mode_single_success_discloses_limitation(real_index, settings) -> None:
    models = {
        ProviderName.OPENAI: ScriptedChatModel(fail="429 insufficient_quota"),
        ProviderName.GEMINI: ScriptedChatModel(fail="503 overloaded"),
        ProviderName.GROQ: ScriptedChatModel(script=[_read(), AIMessage(content=f"See [{VIEWS}:1-5].")]),
    }
    out = _run(real_index, settings, "chat", {"question": "q", "provider": "best"}, models)
    assert out["status"] == "ok" and out["provider"] == "groq"
    assert out["evaluation"]["failed_providers"] == ["gemini", "openai"]
    assert any("Full comparison was not possible" in x for x in out["limitations"])


def test_best_mode_prefers_verified_candidate(real_index, settings) -> None:
    models = {
        ProviderName.OPENAI: ScriptedChatModel(fail="no credits"),
        ProviderName.GEMINI: ScriptedChatModel(script=[AIMessage(content="See [made_up.py:1-3].")
                                                       for _ in range(3)]),
        ProviderName.GROQ: ScriptedChatModel(script=[
            _read(), AIMessage(content=f"See [{VIEWS}:1-5]."),
            AIMessage(content='{"scores": {"A": {"correctness": 0.0}, "B": {"correctness": 1.0}}}'),
        ]),
    }
    out = _run(real_index, settings, "chat", {"question": "q", "provider": "best"}, models)
    assert out["provider"] == "groq" and out["verified"]
    # judge cannot lift an unverified candidate's correctness above 0.5
    assert out["evaluation"]["scores"]["gemini"]["correctness"] <= 0.5


def test_evaluation_weights_are_the_approved_ones() -> None:
    assert EVAL_WEIGHTS == {"correctness": 0.35, "citation_validity": 0.25, "relevance": 0.20,
                            "completeness": 0.15, "clarity": 0.05}
    assert abs(sum(EVAL_WEIGHTS.values()) - 1.0) < 1e-9


def test_all_providers_failing_returns_sanitised_error(real_index, settings) -> None:
    key = settings.provider(ProviderName.GROQ).api_key.get_secret_value()
    out = _run(real_index, settings, "chat", {"question": "q"},
               {ProviderName.GROQ: ScriptedChatModel(fail=f"401 invalid key {key}")})
    assert out["status"] == "error" and out["provider"] is None and out["citations"] == []
    assert "No provider produced an answer" in out["answer"]
    assert key not in str(out) and "groq" in out["provider_errors"]


def test_unconfigured_explicit_provider_is_not_substituted(real_index, fake_env) -> None:
    del fake_env["OPENAI_API_KEY"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    groq = ScriptedChatModel()
    out = _run(real_index, s, "chat", {"question": "q", "provider": "openai"}, {ProviderName.GROQ: groq})
    assert out["status"] == "error" and out["provider"] is None and out["provider_selection"] == "openai"
    assert "openai" in out["provider_errors"] and groq.received == []


@pytest.mark.parametrize("mode", ["chat", "analyze", "generate_tests"])
@pytest.mark.parametrize("provider", ["openai", "gemini", "groq"])
def test_every_mode_with_every_single_provider(real_index, settings, mode, provider) -> None:
    model = ScriptedChatModel(script=[_read(), AIMessage(content=f"Evidence: [{VIEWS}:1-5].")])
    payload = {"chat": {"question": "q"}, "analyze": {"focus": "quality"},
               "generate_tests": {"target_path": VIEWS}}[mode] | {"provider": provider}
    out = _run(real_index, settings, mode, payload, {ProviderName(provider): model})
    assert out["status"] == "ok" and out["provider"] == provider and out["verified"]


def test_payload_mapping() -> None:
    req, task = request_from_payload("analyze", "r1", {"focus": "structure", "path": "src"})
    assert req.mode.value == "analyze" and req.target == "src" and task.value == "code_explanation"
    req, _ = request_from_payload("chat", "r1", {"question": "hi", "history": [
        {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]})
    assert req.provider.value == "groq" and len(req.history) == 2
    req, _ = request_from_payload("chat", "r1", {"question": "hi", "provider": "best"})
    assert req.provider.value == "best"


def test_services_entry_point_resolves() -> None:
    from app import services
    assert services._entry_point("app.agent.graph", "run_agent") is run_agent


def test_vision_rejects_non_description(real_index, settings) -> None:
    """A vision reply that is a hallucinated tool call is not recorded as an observation."""
    groq = ScriptedChatModel(script=[
        tool_call("find_images", query="voucher screenshot"),
        AIMessage(content=f"The screenshot is [{SHOT}:1-1]."),
    ])
    junk = ScriptedChatModel(script=[AIMessage(
        content="I'll explore first.\n<tool_call>\n<function=list_files>\n</function>\n</tool_call>")])
    out = _run(real_index, settings, "chat", {"question": "voucher screen?"},
               {ProviderName.GROQ: groq}, vision=junk)
    assert "vision" not in out and any("Vision Check failed" in x for x in out["limitations"])


class _FlakyToolModel(ScriptedChatModel):
    """Fails like Groq's 400 tool_use_failed a set number of times, then follows its script."""

    flaky: int = 1

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.flaky > 0:
            self.flaky -= 1
            raise RuntimeError("Error code: 400 - {'code': 'tool_use_failed'}")
        return super()._generate(messages, stop, run_manager, **kwargs)


def test_malformed_tool_call_is_retried(real_index, settings) -> None:
    groq = _FlakyToolModel(flaky=1, script=[_read(), AIMessage(content=f"See [{VIEWS}:1-5].")])
    out = _run(real_index, settings, "chat", {"question": "q"}, {ProviderName.GROQ: groq})
    assert out["status"] == "ok" and out["verified"]


def test_malformed_tool_call_retries_are_bounded(real_index, settings) -> None:
    groq = _FlakyToolModel(flaky=99)
    out = _run(real_index, settings, "chat", {"question": "q"}, {ProviderName.GROQ: groq})
    assert out["status"] == "error" and "tool_use_failed" in out["provider_errors"]["groq"]
