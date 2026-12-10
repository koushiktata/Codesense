"""Opt-in live checks that each configured model supports tool calling and image input.

Skipped unless ``CODESENSE_LIVE_TESTS=1``; the normal suite never calls a paid
API. When enabled, each provider gets at most two tiny requests using
synthetic data only (a made-up tool and a generated 64x64 solid-red PNG).

Run with::

    CODESENSE_LIVE_TESTS=1 python -m pytest tests/agent/test_live_capabilities.py -v

Keys are read from ``.env`` and never printed; any error text is passed
through :func:`redact_secrets` before it is reported.
"""

from __future__ import annotations

import base64
import os
import struct
import zlib
from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from app.agent.contracts import ProviderName
from app.agent.llm_config import (
    AgentSettings,
    load_agent_settings,
    redact_secrets,
    resolve_vision_target,
)
from app.agent.providers import create_chat_model, create_vision_model

LIVE_TESTS = True  # exempt from the unit-test config isolation in conftest.py

pytestmark = pytest.mark.skipif(
    os.environ.get("CODESENSE_LIVE_TESTS") != "1",
    reason="live API checks are opt-in: set CODESENSE_LIVE_TESTS=1",
)

# Smallest settings that still let each model answer.
_MINIMAL: dict[ProviderName, dict[str, Any]] = {
    ProviderName.OPENAI: {"max_tokens": 60, "temperature": 0},
    # gemini-2.5-flash is served by a model that ignores thinking_budget and
    # temperature, so neither is sent; allow room for its minimal thinking.
    ProviderName.GEMINI: {"max_output_tokens": 200},
    # Qwen reasons before answering; leave room for it but hide it from output.
    ProviderName.GROQ: {"max_tokens": 400, "temperature": 0, "reasoning_format": "hidden"},
}


@pytest.fixture(scope="module")
def live_settings() -> AgentSettings:
    return load_agent_settings()


def _require(settings: AgentSettings, name: ProviderName) -> None:
    if not settings.provider(name).is_available:
        pytest.skip(f"{name} has no key/model configured")


def _call(settings: AgentSettings, fn: Callable[[], Any]) -> Any:
    """Run ``fn``; on error fail with a redacted message only.

    ``pytest.fail`` is called *outside* the ``except`` block and with
    ``pytrace=False`` so pytest cannot display the original SDK exception
    (whose text may echo part of a key) as chained context.
    """
    try:
        return fn()
    except Exception as exc:
        message = f"{type(exc).__name__}: {redact_secrets(str(exc), settings)[:400]}"
    pytest.fail(message, pytrace=False)


def _served_model(reply: Any) -> str:
    meta = getattr(reply, "response_metadata", {}) or {}
    return str(meta.get("model_name") or meta.get("model") or meta.get("model_version") or "?")


def _solid_png(width: int = 64, height: int = 64, rgb=(255, 0, 0)) -> bytes:
    """A small synthetic PNG (no image library needed).

    64x64 because Groq rejects images under 32 pixels per side.
    """
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(
            ">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    row = b"\x00" + bytes(rgb) * width
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * height))
            + chunk(b"IEND", b""))


@tool
def count_lines(path: str) -> int:
    """Count the lines in a repository file."""
    return 3


@pytest.mark.parametrize("name", list(ProviderName))
def test_tool_calling(live_settings: AgentSettings, name: ProviderName) -> None:
    _require(live_settings, name)
    model = create_chat_model(name, live_settings, **_MINIMAL[name]).bind_tools([count_lines])
    reply = _call(live_settings, lambda: model.invoke(
        "Use the count_lines tool to count the lines in demo.py."))
    print(f"\n[{name}] tool-calling served_by={_served_model(reply)} "
          f"usage={getattr(reply, 'usage_metadata', None)}")
    assert reply.tool_calls, f"{name} returned no tool call"
    call = reply.tool_calls[0]
    assert call["name"] == "count_lines"
    assert call["args"].get("path") == "demo.py"


@pytest.mark.parametrize("name", list(ProviderName))
def test_image_input(live_settings: AgentSettings, name: ProviderName) -> None:
    _require(live_settings, name)
    target = resolve_vision_target(name, live_settings)  # may be a fallback model
    model = create_vision_model(name, live_settings, **_MINIMAL[target.provider])
    data_url = "data:image/png;base64," + base64.b64encode(_solid_png()).decode()
    message = HumanMessage(content=[
        {"type": "text", "text": "What colour is this image? Answer with one word."},
        {"type": "image_url", "image_url": {"url": data_url}},
    ])
    reply = _call(live_settings, lambda: model.invoke([message]))
    print(f"\n[{name}] image target={target.provider}/{target.model} "
          f"served_by={_served_model(reply)} answer={str(reply.content)[:40]!r} "
          f"usage={getattr(reply, 'usage_metadata', None)}")
    assert "red" in str(reply.content).lower(), f"{name} answered {reply.content!r}"
