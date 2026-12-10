"""Chat-model factory. LLM calls are mocked; nothing reaches a provider API."""

from __future__ import annotations

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import SecretStr

from app.agent.contracts import ProviderName
from app.agent.llm_config import (
    MissingAPIKeyError,
    MissingModelError,
    load_agent_settings,
)
from app.agent.providers import (
    PROVIDER_REGISTRY,
    ProviderSpec,
    create_chat_model,
    create_vision_model,
)
from tests.agent.mocks import RecordingChatModel

FAKE_REGISTRY = {
    name: ProviderSpec("tests.agent.mocks", "RecordingChatModel", spec.build_kwargs)
    for name, spec in PROVIDER_REGISTRY.items()
}
MODEL_VARS = {
    ProviderName.OPENAI: "OPENAI_MODEL",
    ProviderName.GEMINI: "GEMINI_MODEL",
    ProviderName.GROQ: "GROQ_MODEL",
}


def test_registry_maps_to_required_langchain_classes() -> None:
    assert {n: (s.module, s.class_name) for n, s in PROVIDER_REGISTRY.items()} == {
        ProviderName.OPENAI: ("langchain_openai", "ChatOpenAI"),
        ProviderName.GEMINI: ("langchain_google_genai", "ChatGoogleGenerativeAI"),
        ProviderName.GROQ: ("langchain_groq", "ChatGroq"),
    }


@pytest.mark.parametrize("name", list(ProviderName))
def test_factory_passes_configured_model_and_key(settings, fake_env, name) -> None:
    model = create_chat_model(name, settings, registry=FAKE_REGISTRY)
    assert isinstance(model, RecordingChatModel)
    kwargs = model.init_kwargs
    assert kwargs["model"] == fake_env[MODEL_VARS[name]]
    assert isinstance(kwargs["api_key"], SecretStr)  # key stays wrapped


@pytest.mark.parametrize("name", list(ProviderName))
def test_mocked_model_invocation(settings, name) -> None:
    model = create_chat_model(name, settings, registry=FAKE_REGISTRY)
    assert model.invoke("hello").content == "mock answer"


def test_overrides_are_forwarded(settings) -> None:
    model = create_chat_model(ProviderName.GROQ, settings, registry=FAKE_REGISTRY,
                              temperature=0)
    assert model.init_kwargs["temperature"] == 0


def test_factory_rejects_missing_key(fake_env) -> None:
    del fake_env["OPENAI_API_KEY"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingAPIKeyError):
        create_chat_model(ProviderName.OPENAI, s, registry=FAKE_REGISTRY)


def test_factory_rejects_missing_model(fake_env) -> None:
    del fake_env["GEMINI_MODEL"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingModelError):
        create_chat_model(ProviderName.GEMINI, s, registry=FAKE_REGISTRY)


@pytest.mark.parametrize("name", list(ProviderName))
def test_real_classes_construct_offline(settings, name) -> None:
    """Real SDK classes accept our kwargs. Construction makes no API call."""
    model = create_chat_model(name, settings)
    assert isinstance(model, BaseChatModel)
    assert type(model).__name__ == PROVIDER_REGISTRY[name].class_name


def test_vision_model_defaults_to_main_model(settings, fake_env) -> None:
    model = create_vision_model(ProviderName.GROQ, settings, registry=FAKE_REGISTRY)
    assert model.init_kwargs["model"] == fake_env["GROQ_MODEL"]


def test_vision_model_cross_provider_fallback(fake_env) -> None:
    fake_env |= {"GROQ_VISION_PROVIDER": "gemini", "GROQ_VISION_MODEL": "gemini-vision"}
    s = load_agent_settings(env_file=None, environ=fake_env)
    model = create_vision_model(ProviderName.GROQ, s)  # real class, no network
    assert type(model).__name__ == "ChatGoogleGenerativeAI"
    assert model.model.endswith("gemini-vision")


def test_vision_model_never_silently_disabled(fake_env) -> None:
    del fake_env["GROQ_MODEL"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingModelError):
        create_vision_model(ProviderName.GROQ, s, registry=FAKE_REGISTRY)
