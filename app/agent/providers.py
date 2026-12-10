"""Chat-model factory for the supported providers.

Maps each :class:`ProviderName` to its LangChain chat class:

* ``openai`` -> ``langchain_openai.ChatOpenAI``
* ``gemini`` -> ``langchain_google_genai.ChatGoogleGenerativeAI``
* ``groq``   -> ``langchain_groq.ChatGroq``

Provider packages are imported lazily, so importing this module costs nothing
and an unused provider's SDK never loads. Creating a model performs no network
I/O; calls happen only when the Investigator invokes it.

Tests substitute fakes through the ``registry`` argument of
:func:`create_chat_model`, so no paid API calls are ever needed.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from app.agent.contracts import ProviderName
from app.agent.llm_config import (
    AgentSettings,
    MissingAPIKeyError,
    MissingModelError,
    ProviderSettings,
    resolve_vision_target,
)

__all__ = [
    "PROVIDER_REGISTRY",
    "ProviderSpec",
    "create_chat_model",
    "create_vision_model",
]

KwargsBuilder = Callable[[ProviderSettings, AgentSettings], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """How to build one provider's chat model.

    Attributes:
        module: Import path of the LangChain integration package.
        class_name: Chat model class inside ``module``.
        build_kwargs: Maps settings to constructor kwargs; each class names its
            timeout/retry parameters differently.
    """

    module: str
    class_name: str
    build_kwargs: KwargsBuilder

    def load_class(self) -> type[BaseChatModel]:
        """Import and return the chat model class."""
        return getattr(importlib.import_module(self.module), self.class_name)


def _openai_kwargs(p: ProviderSettings, s: AgentSettings) -> dict[str, Any]:
    return {"model": p.model, "api_key": p.api_key, "timeout": s.llm_timeout_seconds,
            "max_retries": 2}


def _gemini_kwargs(p: ProviderSettings, s: AgentSettings) -> dict[str, Any]:
    return {"model": p.model, "api_key": p.api_key,
            "request_timeout": s.llm_timeout_seconds, "retries": 2}


def _groq_kwargs(p: ProviderSettings, s: AgentSettings) -> dict[str, Any]:
    return {"model": p.model, "api_key": p.api_key, "timeout": s.llm_timeout_seconds,
            "max_retries": 2}


PROVIDER_REGISTRY: Mapping[ProviderName, ProviderSpec] = {
    ProviderName.OPENAI: ProviderSpec("langchain_openai", "ChatOpenAI", _openai_kwargs),
    ProviderName.GEMINI: ProviderSpec(
        "langchain_google_genai", "ChatGoogleGenerativeAI", _gemini_kwargs
    ),
    ProviderName.GROQ: ProviderSpec("langchain_groq", "ChatGroq", _groq_kwargs),
}


def create_chat_model(
    provider: ProviderName,
    settings: AgentSettings,
    *,
    registry: Mapping[ProviderName, ProviderSpec] = PROVIDER_REGISTRY,
    **overrides: Any,
) -> BaseChatModel:
    """Instantiate the chat model for ``provider``.

    Args:
        provider: Which provider to build.
        settings: Loaded agent settings (key + model id must be present).
        registry: Provider specs; tests pass fakes here.
        **overrides: Extra constructor kwargs (e.g. ``temperature=0``).

    Raises:
        MissingAPIKeyError: the provider has no API key.
        MissingModelError: the provider has no model id.
    """
    cfg = settings.provider(provider)
    if cfg.api_key is None:
        raise MissingAPIKeyError(provider)
    if cfg.model is None:
        raise MissingModelError(provider)
    return _instantiate(cfg, settings, registry, overrides)


def create_vision_model(
    provider: ProviderName,
    settings: AgentSettings,
    *,
    registry: Mapping[ProviderName, ProviderSpec] = PROVIDER_REGISTRY,
    **overrides: Any,
) -> BaseChatModel:
    """Instantiate the image-capable model for ``provider``'s Vision Check.

    Uses the provider's main model unless a separate vision model (possibly on
    another provider) is configured; see :func:`resolve_vision_target`.

    Raises:
        MissingModelError / MissingAPIKeyError: the vision target is unusable.
    """
    target = resolve_vision_target(provider, settings)
    target_cfg = settings.provider(target.provider).model_copy(
        update={"model": target.model}
    )
    return _instantiate(target_cfg, settings, registry, overrides)


def _instantiate(
    cfg: ProviderSettings,
    settings: AgentSettings,
    registry: Mapping[ProviderName, ProviderSpec],
    overrides: Mapping[str, Any],
) -> BaseChatModel:
    spec = registry[cfg.name]
    kwargs = spec.build_kwargs(cfg, settings) | dict(overrides)
    return spec.load_class()(**kwargs)
