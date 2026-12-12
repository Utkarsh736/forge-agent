"""Application configuration loaded and validated at the composition root."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
)

DEFAULT_TIMEOUT = 60.0
DEFAULT_PROVIDER = "groq"
ENV_PROVIDER = "FORGE_PROVIDER"
ENV_BASE_URL = "FORGE_BASE_URL"

_ENV_LOADED = False


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """Environment and endpoint defaults for a provider family."""

    name: str
    base_url: str
    api_key_env: str
    model_env: str
    timeout_env: str


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "groq": ProviderPreset(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        model_env="GROQ_MODEL",
        timeout_env="GROQ_TIMEOUT",
    ),
}


class ConfigError(RuntimeError):
    """Raised when application configuration cannot be loaded or is invalid."""


class ProviderConfig(BaseModel):
    """Validated settings for an OpenAI-compatible provider."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    base_url: str
    api_key: SecretStr = Field(repr=False)
    model: str
    timeout: float = Field(default=DEFAULT_TIMEOUT, gt=0, allow_inf_nan=False)

    @field_validator("name", "base_url", "model", mode="before")
    @classmethod
    def _strip_required_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("must not be blank")
        return value

    @field_validator("api_key", mode="before")
    @classmethod
    def _strip_secret(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("must not be blank")
        return value

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value.rstrip("/")


class AppConfig(BaseModel):
    """Top-level application configuration."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    provider: ProviderConfig


def load_env() -> None:
    """Load ``.env`` once, without overriding already-exported variables."""
    global _ENV_LOADED

    if _ENV_LOADED:
        return

    load_dotenv(override=False)
    _ENV_LOADED = True


def load_config(
    *,
    environ: Mapping[str, str] | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float | str | None = None,
) -> AppConfig:
    """Build validated configuration.

    Precedence is explicit: CLI override, then environment (which includes values
    loaded from ``.env``), then the preset or built-in default.
    """
    env = os.environ if environ is None else environ

    preset = _resolve_preset(provider, env)
    values = {
        "name": preset.name,
        "base_url": _resolve_base_url(base_url, env, preset),
        "api_key": _required_text(preset.api_key_env, api_key, env),
        "model": _required_text(preset.model_env, model, env),
        "timeout": _resolve_timeout(timeout, env, preset.timeout_env),
    }

    try:
        provider_config = ProviderConfig(**values)
    except ValidationError as exc:
        raise ConfigError(
            f"Invalid configuration: {_format_validation_error(exc)}"
        ) from exc

    return AppConfig(provider=provider_config)


def _resolve_preset(
    cli_value: str | None,
    environ: Mapping[str, str],
) -> ProviderPreset:
    value = cli_value if cli_value is not None else environ.get(ENV_PROVIDER)
    name = (value or DEFAULT_PROVIDER).strip().lower() or DEFAULT_PROVIDER

    preset = PROVIDER_PRESETS.get(name)
    if preset is None:
        available = ", ".join(sorted(PROVIDER_PRESETS))
        raise ConfigError(
            f"Unknown provider '{name}'. Available providers: {available}."
        )

    return preset


def _resolve_base_url(
    cli_value: str | None,
    environ: Mapping[str, str],
    preset: ProviderPreset,
) -> str:
    value = cli_value if cli_value is not None else environ.get(ENV_BASE_URL)

    if value is None or (isinstance(value, str) and not value.strip()):
        return preset.base_url
    if not isinstance(value, str):
        return str(value)

    return value.strip()


def _required_text(
    name: str,
    cli_value: str | None,
    environ: Mapping[str, str],
) -> str:
    value = cli_value if cli_value is not None else environ.get(name)

    if value is None:
        raise ConfigError(f"{name} is not set. Add {name}=... to .env or export it.")
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must not be blank.")

    return value.strip()


def _resolve_timeout(
    cli_value: float | str | None,
    environ: Mapping[str, str],
    env_name: str,
) -> float:
    value = cli_value if cli_value is not None else environ.get(env_name)

    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_TIMEOUT

    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{env_name} must be a number of seconds.") from exc

    if not math.isfinite(timeout) or timeout <= 0:
        raise ConfigError(f"{env_name} must be greater than 0.")

    return timeout


def _format_validation_error(error: ValidationError) -> str:
    """Render a Pydantic validation error as a short, user-facing message."""
    messages = []
    for detail in error.errors():
        location = ".".join(str(part) for part in detail["loc"])
        messages.append(f"{location}: {detail['msg']}")
    return "; ".join(messages)
