"""LLM provider configuration for the agent (OpenAI, Gemini, Groq, ``best``).

Settings are read from the local ``.env`` file with python-dotenv, with real
process environment variables taking precedence. Nothing here performs network
calls, and secrets are held as :class:`pydantic.SecretStr` so they never appear
in ``repr``, logs or exception messages.

Environment variables
---------------------
==============================  ==========================================
``OPENAI_API_KEY``              OpenAI credential (ChatOpenAI)
``GOOGLE_API_KEY``              Gemini credential (ChatGoogleGenerativeAI)
``GROQ_API_KEY``                Groq credential (ChatGroq)
``OPENAI_MODEL``                OpenAI model id (no default)
``GEMINI_MODEL``                Gemini model id (no default)
``GROQ_MODEL``                  Groq model id (no default)
``<P>_VISION_PROVIDER``         Optional: provider used for <P>'s Vision Check
``<P>_VISION_MODEL``            Optional: model used for <P>'s Vision Check
``AGENT_MAX_REPAIR_ATTEMPTS``   Verifier -> Investigator retries (default 2)
``AGENT_LLM_TIMEOUT_SECONDS``   Per-call LLM timeout (default 60)
==============================  ==========================================

``<P>`` is ``OPENAI``, ``GEMINI`` or ``GROQ``.

Model ids deliberately have no defaults: an unverified id must never be
hardcoded. A provider counts as *available* only when both its key and its
model id are configured.

Vision Check: by default each provider's Vision Check uses that provider's
main model. If the main model cannot accept images, configure a
vision-capable model for it, on the same provider (``<P>_VISION_MODEL`` only)
or on another one (``<P>_VISION_PROVIDER`` and ``<P>_VISION_MODEL``).
Vision is never silently disabled: :func:`resolve_vision_target` raises if
the configured target is unusable.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from app.agent.contracts import ProviderName, ProviderSelection

__all__ = [
    "DEFAULT_ENV_FILE",
    "REPO_ENV_FILE",
    "AgentSettings",
    "InvalidProviderSelectionError",
    "InvalidSettingsError",
    "MissingAPIKeyError",
    "MissingModelError",
    "NoProviderAvailableError",
    "ProviderConfigError",
    "ProviderSettings",
    "VisionTarget",
    "load_agent_settings",
    "parse_provider_selection",
    "redact_secrets",
    "resolve_providers",
    "resolve_vision_target",
]

REPO_ENV_FILE: Path = Path(__file__).resolve().parents[2] / ".env"
"""The repository-root ``.env`` (git-ignored). Read-only: never written by this code."""

DEFAULT_ENV_FILE: Path = REPO_ENV_FILE
"""File read when :func:`load_agent_settings` gets no ``env_file``.

Resolved at call time, so the unit-test suite can point it at an empty
temporary file and never touch the real credentials.
"""


class _UseDefault:
    """Sentinel type: 'use DEFAULT_ENV_FILE as it is at call time'."""


_USE_DEFAULT = _UseDefault()

_KEY_VARS: dict[ProviderName, str] = {
    ProviderName.OPENAI: "OPENAI_API_KEY",
    ProviderName.GEMINI: "GOOGLE_API_KEY",
    ProviderName.GROQ: "GROQ_API_KEY",
}
_MODEL_VARS: dict[ProviderName, str] = {
    ProviderName.OPENAI: "OPENAI_MODEL",
    ProviderName.GEMINI: "GEMINI_MODEL",
    ProviderName.GROQ: "GROQ_MODEL",
}


def _vision_provider_var(name: ProviderName) -> str:
    return f"{name.value.upper()}_VISION_PROVIDER"


def _vision_model_var(name: ProviderName) -> str:
    return f"{name.value.upper()}_VISION_MODEL"


# --------------------------------------------------------------------------- #
# Errors (messages name variables, never values)
# --------------------------------------------------------------------------- #
class ProviderConfigError(ValueError):
    """Base class for provider configuration problems."""


class InvalidProviderSelectionError(ProviderConfigError):
    """The user asked for a provider that is not openai, gemini, groq or best."""


class MissingAPIKeyError(ProviderConfigError):
    """The selected provider has no API key configured."""

    def __init__(self, provider: ProviderName) -> None:
        self.provider = provider
        super().__init__(
            f"Provider '{provider}' is not configured: set {_KEY_VARS[provider]} in .env"
        )


class MissingModelError(ProviderConfigError):
    """The selected provider has no model id configured."""

    def __init__(self, provider: ProviderName) -> None:
        self.provider = provider
        super().__init__(
            f"Provider '{provider}' has no model: set {_MODEL_VARS[provider]} in .env"
        )


class NoProviderAvailableError(ProviderConfigError):
    """``best`` was requested but no provider has both a key and a model."""


class InvalidSettingsError(ProviderConfigError):
    """A non-secret setting (e.g. retry limit) has an invalid value."""


# --------------------------------------------------------------------------- #
# Settings models
# --------------------------------------------------------------------------- #
class ProviderSettings(BaseModel):
    """Credentials, model id and optional Vision Check override for one provider."""

    model_config = ConfigDict(frozen=True)

    name: ProviderName
    api_key: SecretStr | None = None
    model: str | None = None
    vision_provider: ProviderName | None = Field(
        default=None, description="Provider for this provider's Vision Check; None = self."
    )
    vision_model: str | None = Field(
        default=None, description="Model for this provider's Vision Check; None = main model."
    )

    @property
    def is_available(self) -> bool:
        """True when both the key and the model id are configured."""
        return self.api_key is not None and self.model is not None


class VisionTarget(BaseModel):
    """The model that will run a provider's Vision Check."""

    model_config = ConfigDict(frozen=True)

    provider: ProviderName
    model: str
    is_fallback: bool = Field(
        description="True when a separately configured model replaces the main model."
    )


class AgentSettings(BaseModel):
    """All agent settings. Safe to log: secrets are masked."""

    model_config = ConfigDict(frozen=True)

    providers: dict[ProviderName, ProviderSettings]
    max_repair_attempts: int = Field(default=2, ge=0, le=10)
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=600)

    def provider(self, name: ProviderName) -> ProviderSettings:
        """Settings for ``name`` (always present, possibly unconfigured)."""
        return self.providers[name]

    def available_providers(self) -> tuple[ProviderName, ...]:
        """Configured providers, in the fixed :class:`ProviderName` order."""
        return tuple(p for p in ProviderName if self.providers[p].is_available)


def _clean(value: str | None) -> str | None:
    """Treat unset, empty or whitespace-only values as missing."""
    if value is None:
        return None
    value = value.strip()
    return value or None


def load_agent_settings(
    env_file: str | Path | None | _UseDefault = _USE_DEFAULT,
    environ: Mapping[str, str] | None = None,
) -> AgentSettings:
    """Load settings from ``env_file`` overlaid with ``environ``.

    The process environment is *not* modified (``dotenv_values`` is used
    rather than ``load_dotenv``), so keys are not leaked to subprocesses such
    as the static scanners.

    Args:
        env_file: Path of the ``.env`` file, ``None`` to skip it, or omitted
            for :data:`DEFAULT_ENV_FILE`. A missing file is treated as empty.
            The file is only ever read.
        environ: Overriding variables; defaults to ``os.environ``.

    Raises:
        InvalidSettingsError: if a numeric setting is malformed or out of range.
    """
    if isinstance(env_file, _UseDefault):
        env_file = DEFAULT_ENV_FILE
    values: dict[str, str | None] = {}
    if env_file is not None and Path(env_file).is_file():
        values.update(dotenv_values(env_file))
    values.update(os.environ if environ is None else environ)

    providers = {name: _provider_settings(name, values) for name in ProviderName}

    overrides: dict[str, str] = {}
    if (v := _clean(values.get("AGENT_MAX_REPAIR_ATTEMPTS"))) is not None:
        overrides["max_repair_attempts"] = v
    if (v := _clean(values.get("AGENT_LLM_TIMEOUT_SECONDS"))) is not None:
        overrides["llm_timeout_seconds"] = v

    try:
        return AgentSettings(providers=providers, **overrides)
    except ValidationError as exc:
        fields = ", ".join(str(e["loc"][0]) for e in exc.errors())
        raise InvalidSettingsError(f"Invalid agent settings: {fields}") from None


def _provider_settings(name: ProviderName, values: Mapping[str, str | None]) -> ProviderSettings:
    """Build one provider's settings, validating its Vision Check override."""
    key = _clean(values.get(_KEY_VARS[name]))
    vision_provider_raw = _clean(values.get(_vision_provider_var(name)))
    vision_model = _clean(values.get(_vision_model_var(name)))

    vision_provider: ProviderName | None = None
    if vision_provider_raw is not None:
        try:
            vision_provider = ProviderName(vision_provider_raw.lower())
        except ValueError:
            raise InvalidSettingsError(
                f"{_vision_provider_var(name)} must be one of: "
                + ", ".join(p.value for p in ProviderName)
            ) from None
    if vision_provider not in (None, name) and vision_model is None:
        raise InvalidSettingsError(
            f"{_vision_model_var(name)} is required when {_vision_provider_var(name)} "
            "names another provider"
        )

    return ProviderSettings(
        name=name,
        api_key=SecretStr(key) if key else None,
        model=_clean(values.get(_MODEL_VARS[name])),
        vision_provider=vision_provider,
        vision_model=vision_model,
    )


# --------------------------------------------------------------------------- #
# Provider selection
# --------------------------------------------------------------------------- #
def parse_provider_selection(value: str | ProviderSelection) -> ProviderSelection:
    """Normalise user input (case/whitespace-insensitive) to a selection.

    Raises:
        InvalidProviderSelectionError: for anything but openai/gemini/groq/best.
    """
    if isinstance(value, ProviderSelection):
        return value
    try:
        return ProviderSelection(str(value).strip().lower())
    except ValueError:
        allowed = ", ".join(s.value for s in ProviderSelection)
        raise InvalidProviderSelectionError(
            f"Unknown provider {value!r}; expected one of: {allowed}"
        ) from None


def resolve_providers(
    selection: str | ProviderSelection, settings: AgentSettings
) -> tuple[ProviderName, ...]:
    """Turn a user selection into the providers that will investigate.

    * A single provider must be fully configured, otherwise a specific error
      is raised so the API can report exactly what is missing.
    * ``best`` runs every available provider and silently skips the rest; it
      fails only if none is available.
    """
    selection = parse_provider_selection(selection)
    if selection is ProviderSelection.BEST:
        available = settings.available_providers()
        if not available:
            raise NoProviderAvailableError(
                "Mode 'best' needs at least one provider with both an API key and a "
                "model id configured"
            )
        return available

    name = ProviderName(selection.value)
    cfg = settings.provider(name)
    if cfg.api_key is None:
        raise MissingAPIKeyError(name)
    if cfg.model is None:
        raise MissingModelError(name)
    return (name,)


def resolve_vision_target(provider: ProviderName, settings: AgentSettings) -> VisionTarget:
    """Pick the model that runs ``provider``'s Vision Check.

    Defaults to the provider's own main model. A separately configured model
    (same or other provider) is used when ``<P>_VISION_MODEL`` is set.

    Raises:
        MissingModelError: no model is configured for the Vision Check.
        MissingAPIKeyError: the vision provider has no API key.
    """
    cfg = settings.provider(provider)
    target_provider = cfg.vision_provider or provider
    model = cfg.vision_model or cfg.model
    if model is None:
        raise MissingModelError(provider)
    if settings.provider(target_provider).api_key is None:
        raise MissingAPIKeyError(target_provider)
    return VisionTarget(
        provider=target_provider,
        model=model,
        is_fallback=target_provider is not provider or model != cfg.model,
    )


_MIN_FRAGMENT = 12
"""Shortest run of a key's characters treated as a leak (truncated echoes)."""

_MIN_MASK_EDGE = 3
"""Shortest visible head/tail of a masked echo that is matched to a key."""

_TOKEN = re.compile(r"[A-Za-z0-9_\-.]{" + str(_MIN_FRAGMENT) + ",}")
_MASKED_ECHO = re.compile(
    r"(?P<head>[A-Za-z0-9_\-.]*)(?:\*{2,}|\.{3,}|…+)(?P<tail>[A-Za-z0-9_\-.]*)"
)


def _redact_one(text: str, secret: str) -> str:
    """Remove every recognisable form of one secret from ``text``."""
    # 1. The full key.
    text = text.replace(secret, "***")
    # 2. Truncated fragments, e.g. an SDK printing the first 20 characters.
    text = _TOKEN.sub(lambda m: "***" if m.group(0) in secret else m.group(0), text)

    # 3. Masked echoes such as "sk-proj-***wxyz" (OpenAI shows head + tail).
    def masked(m: re.Match[str]) -> str:
        head, tail = m.group("head"), m.group("tail")
        if (len(head) >= _MIN_MASK_EDGE and secret.startswith(head)) or (
            len(tail) >= _MIN_MASK_EDGE and secret.endswith(tail)
        ):
            return "***"
        return m.group(0)

    return _MASKED_ECHO.sub(masked, text)


def redact_secrets(text: str, settings: AgentSettings) -> str:
    """Remove every configured API key from ``text``.

    Catches the full key, truncated fragments of at least
    :data:`_MIN_FRAGMENT` characters, and partially masked echoes like
    ``sk-proj-***wxyz`` that provider SDKs put in authentication errors.
    Used before error messages reach state, API responses, SQLite or logs.
    """
    for cfg in settings.providers.values():
        if cfg.api_key is not None and (secret := cfg.api_key.get_secret_value()):
            text = _redact_one(text, secret)
    return text
