"""Configuration loading, provider selection and missing-key handling."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from app.agent import llm_config
from app.agent.contracts import ProviderName, ProviderSelection
from app.agent.llm_config import (
    REPO_ENV_FILE,
    InvalidProviderSelectionError,
    InvalidSettingsError,
    MissingAPIKeyError,
    MissingModelError,
    NoProviderAvailableError,
    load_agent_settings,
    parse_provider_selection,
    redact_secrets,
    resolve_providers,
    resolve_vision_target,
)


# --------------------------------------------------------------------------- #
# Configuration loading
# --------------------------------------------------------------------------- #
def test_loads_from_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=gsk-file\nGROQ_MODEL=groq-file-model\n"
                   "AGENT_MAX_REPAIR_ATTEMPTS=3\n")
    s = load_agent_settings(env_file=env, environ={})
    groq = s.provider(ProviderName.GROQ)
    assert groq.api_key is not None and groq.api_key.get_secret_value() == "gsk-file"
    assert groq.model == "groq-file-model"
    assert s.max_repair_attempts == 3
    assert s.available_providers() == (ProviderName.GROQ,)


def test_process_environment_overrides_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("GROQ_API_KEY=from-file\nGROQ_MODEL=file-model\n")
    s = load_agent_settings(env_file=env, environ={"GROQ_MODEL": "env-model"})
    assert s.provider(ProviderName.GROQ).model == "env-model"


def test_missing_env_file_is_treated_as_empty(tmp_path: Path) -> None:
    s = load_agent_settings(env_file=tmp_path / "absent.env", environ={})
    assert s.available_providers() == ()
    assert s.max_repair_attempts == 2
    assert s.llm_timeout_seconds == 60.0


def test_blank_values_count_as_missing() -> None:
    s = load_agent_settings(env_file=None,
                            environ={"OPENAI_API_KEY": "   ", "OPENAI_MODEL": ""})
    cfg = s.provider(ProviderName.OPENAI)
    assert cfg.api_key is None and cfg.model is None


def test_does_not_modify_process_environment(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("CODESENSE_TEST_ONLY_KEY=should-not-leak\n")
    load_agent_settings(env_file=env)
    assert "CODESENSE_TEST_ONLY_KEY" not in os.environ


def test_secrets_never_appear_in_repr_or_dump(settings, fake_env) -> None:
    rendered = repr(settings) + str(settings) + settings.model_dump_json()
    for var in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        assert fake_env[var] not in rendered


@pytest.mark.parametrize("var,value", [
    ("AGENT_MAX_REPAIR_ATTEMPTS", "-1"),
    ("AGENT_MAX_REPAIR_ATTEMPTS", "lots"),
    ("AGENT_LLM_TIMEOUT_SECONDS", "0"),
])
def test_invalid_numeric_settings_rejected(var: str, value: str) -> None:
    field = {"AGENT_MAX_REPAIR_ATTEMPTS": "max_repair_attempts",
             "AGENT_LLM_TIMEOUT_SECONDS": "llm_timeout_seconds"}[var]
    with pytest.raises(InvalidSettingsError, match=field):
        load_agent_settings(env_file=None, environ={var: value})


def test_default_env_file_is_git_ignored() -> None:
    repo_root = REPO_ENV_FILE.parent
    result = subprocess.run(
        ["git", "check-ignore", "-q", str(REPO_ENV_FILE)],
        cwd=repo_root, capture_output=True, check=False,
    )
    assert result.returncode == 0, ".env must be listed in .gitignore"


# --------------------------------------------------------------------------- #
# Provider selection
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("openai", ProviderSelection.OPENAI),
    (" Gemini ", ProviderSelection.GEMINI),
    ("GROQ", ProviderSelection.GROQ),
    ("best", ProviderSelection.BEST),
    (ProviderSelection.BEST, ProviderSelection.BEST),
])
def test_parse_valid_selection(raw, expected) -> None:
    assert parse_provider_selection(raw) is expected


@pytest.mark.parametrize("raw", ["anthropic", "", "open ai", "all"])
def test_parse_invalid_selection(raw: str) -> None:
    with pytest.raises(InvalidProviderSelectionError):
        parse_provider_selection(raw)


@pytest.mark.parametrize("name", list(ProviderName))
def test_single_provider_resolves_to_itself(settings, name: ProviderName) -> None:
    assert resolve_providers(name.value, settings) == (name,)


def test_best_uses_all_available_in_fixed_order(settings) -> None:
    assert resolve_providers("best", settings) == (
        ProviderName.OPENAI, ProviderName.GEMINI, ProviderName.GROQ,
    )


def test_best_skips_unconfigured_providers(fake_env) -> None:
    del fake_env["GOOGLE_API_KEY"]
    del fake_env["OPENAI_MODEL"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    assert resolve_providers("best", s) == (ProviderName.GROQ,)


def test_best_with_nothing_configured_fails() -> None:
    s = load_agent_settings(env_file=None, environ={})
    with pytest.raises(NoProviderAvailableError):
        resolve_providers("best", s)


# --------------------------------------------------------------------------- #
# Missing API keys / models
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,key_var", [
    (ProviderName.OPENAI, "OPENAI_API_KEY"),
    (ProviderName.GEMINI, "GOOGLE_API_KEY"),
    (ProviderName.GROQ, "GROQ_API_KEY"),
])
def test_explicit_provider_without_key(fake_env, name, key_var) -> None:
    del fake_env[key_var]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingAPIKeyError) as exc:
        resolve_providers(name, s)
    assert exc.value.provider is name
    assert key_var in str(exc.value)  # tells the user what to set...
    for secret_var in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY"):
        if secret_var in fake_env:   # ...without echoing any secret
            assert fake_env[secret_var] not in str(exc.value)


def test_explicit_provider_without_model(fake_env) -> None:
    del fake_env["GROQ_MODEL"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingModelError, match="GROQ_MODEL"):
        resolve_providers("groq", s)


def test_unit_tests_never_read_the_real_env_file() -> None:
    assert llm_config.DEFAULT_ENV_FILE != REPO_ENV_FILE
    assert load_agent_settings().available_providers() == ()


def test_unit_tests_do_not_inherit_provider_variables() -> None:
    leaked = [k for k in os.environ
              if k.endswith(("_API_KEY", "_MODEL")) and k.split("_")[0] in
              ("OPENAI", "GOOGLE", "GEMINI", "GROQ")]
    assert leaked == []


def test_redact_secrets_masks_every_key(settings, fake_env) -> None:
    leaked = f"401 for key {fake_env['GROQ_API_KEY']} and {fake_env['OPENAI_API_KEY']}"
    cleaned = redact_secrets(leaked, settings)
    assert fake_env["GROQ_API_KEY"] not in cleaned
    assert fake_env["OPENAI_API_KEY"] not in cleaned
    assert cleaned.count("***") == 2


# --------------------------------------------------------------------------- #
# Vision Check target (fallback model when the main model lacks image input)
# --------------------------------------------------------------------------- #
def test_vision_defaults_to_main_model(settings, fake_env) -> None:
    for name in ProviderName:
        target = resolve_vision_target(name, settings)
        assert target.provider is name
        assert target.model == settings.provider(name).model
        assert target.is_fallback is False


def test_vision_same_provider_override(fake_env) -> None:
    fake_env["GROQ_VISION_MODEL"] = "groq-vision-model"
    s = load_agent_settings(env_file=None, environ=fake_env)
    target = resolve_vision_target(ProviderName.GROQ, s)
    assert (target.provider, target.model, target.is_fallback) == (
        ProviderName.GROQ, "groq-vision-model", True)


def test_vision_cross_provider_override(fake_env) -> None:
    fake_env |= {"GROQ_VISION_PROVIDER": "Gemini", "GROQ_VISION_MODEL": "gemini-vision"}
    s = load_agent_settings(env_file=None, environ=fake_env)
    target = resolve_vision_target(ProviderName.GROQ, s)
    assert (target.provider, target.model, target.is_fallback) == (
        ProviderName.GEMINI, "gemini-vision", True)


def test_vision_cross_provider_requires_model(fake_env) -> None:
    fake_env["GROQ_VISION_PROVIDER"] = "gemini"
    with pytest.raises(InvalidSettingsError, match="GROQ_VISION_MODEL"):
        load_agent_settings(env_file=None, environ=fake_env)


def test_vision_provider_must_be_known(fake_env) -> None:
    fake_env |= {"OPENAI_VISION_PROVIDER": "best", "OPENAI_VISION_MODEL": "m"}
    with pytest.raises(InvalidSettingsError, match="OPENAI_VISION_PROVIDER"):
        load_agent_settings(env_file=None, environ=fake_env)


def test_vision_target_needs_key_of_vision_provider(fake_env) -> None:
    fake_env |= {"GROQ_VISION_PROVIDER": "openai", "GROQ_VISION_MODEL": "gpt-vision"}
    del fake_env["OPENAI_API_KEY"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingAPIKeyError) as exc:
        resolve_vision_target(ProviderName.GROQ, s)
    assert exc.value.provider is ProviderName.OPENAI


def test_vision_target_needs_some_model(fake_env) -> None:
    del fake_env["GEMINI_MODEL"]
    s = load_agent_settings(env_file=None, environ=fake_env)
    with pytest.raises(MissingModelError):
        resolve_vision_target(ProviderName.GEMINI, s)


# --------------------------------------------------------------------------- #
# Redaction of partial / masked key echoes
# --------------------------------------------------------------------------- #
LONG_KEY = "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"


@pytest.fixture
def long_key_settings():
    return load_agent_settings(env_file=None, environ={"OPENAI_API_KEY": LONG_KEY})


@pytest.mark.parametrize("message", [
    "Incorrect API key provided: sk-proj-***6789. Find your key at ...",   # OpenAI style
    "Incorrect API key provided: sk-proj-Ab****************6789.",
    "key=sk-proj-AbCd...",                                                  # truncated + dots
    "bad key 'sk-proj-AbCdEfGhIjKl' rejected",                             # truncated prefix
    "suffix only: …WxYz0123456789",
    f"full key {LONG_KEY}",
])
def test_redaction_catches_partial_and_masked_echoes(long_key_settings, message) -> None:
    cleaned = redact_secrets(message, long_key_settings)
    assert "***" in cleaned
    for fragment in ("sk-proj-", "AbCdEfGhIjKl", "6789", "WxYz"):
        assert fragment not in cleaned, cleaned


@pytest.mark.parametrize("message", [
    "Error code: 401 - invalid_request_error",
    "rate limited, retry after 2s ... please wait",
    "password: ******** (not a provider key)",
])
def test_redaction_leaves_unrelated_text(long_key_settings, message) -> None:
    assert redact_secrets(message, long_key_settings) == message


def test_redaction_on_real_openai_error_shape(fake_env) -> None:
    key = "your_actual_key_for_tests"
    s = load_agent_settings(env_file=None, environ={"OPENAI_API_KEY": key})
    msg = "Error code: 401 - Incorrect API key provided: your_act***ests."
    assert "your_act" not in redact_secrets(msg, s)
