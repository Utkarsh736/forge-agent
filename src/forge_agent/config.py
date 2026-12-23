"""Application configuration loaded and validated at the composition root."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

DEFAULT_TIMEOUT = 60.0
DEFAULT_PROVIDER = "groq"
DEFAULT_MAX_STEPS = 8
DEFAULT_RESERVE_TOKENS = 0
ENV_PROVIDER = "FORGE_PROVIDER"
ENV_BASE_URL = "FORGE_BASE_URL"
ENV_SESSIONS_DIR = "FORGE_SESSIONS_DIR"
ENV_MAX_STEPS = "FORGE_MAX_STEPS"
ENV_MAX_CONTEXT_TOKENS = "FORGE_MAX_CONTEXT_TOKENS"
ENV_RESERVE_TOKENS = "FORGE_RESERVE_TOKENS"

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


def default_sessions_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Default local sessions directory, honoring ``XDG_DATA_HOME``."""
    env = os.environ if environ is None else environ
    xdg = env.get("XDG_DATA_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "forge" / "sessions"
    return Path.home() / ".local" / "share" / "forge" / "sessions"


class AppConfig(BaseModel):
    """Top-level application configuration."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    provider: ProviderConfig
    sessions_dir: Path = Field(default_factory=default_sessions_dir)
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=0)
    max_context_tokens: int | None = Field(default=None, gt=0)
    reserve_tokens: int = Field(default=DEFAULT_RESERVE_TOKENS, ge=0)

    @model_validator(mode="after")
    def _check_reserve(self) -> AppConfig:
        if (
            self.max_context_tokens is not None
            and self.reserve_tokens >= self.max_context_tokens
        ):
            raise ValueError("reserve_tokens must be less than max_context_tokens")
        return self


def resolve_sessions_dir(
    environ: Mapping[str, str] | None = None,
    cli_value: str | Path | None = None,
) -> Path:
    """Sessions directory by precedence: CLI, ``FORGE_SESSIONS_DIR``, default.

    Resolvable without provider credentials so session listing and reset
    work before :func:`load_config` has validated anything else.
    """
    env = os.environ if environ is None else environ
    value = cli_value if cli_value is not None else env.get(ENV_SESSIONS_DIR)
    if value is None or (isinstance(value, str) and not value.strip()):
        return default_sessions_dir(env)
    return Path(value).expanduser()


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
    sessions_dir: str | Path | None = None,
    max_steps: int | str | None = None,
    max_context_tokens: int | str | None = None,
    reserve_tokens: int | str | None = None,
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

    budgets = {
        "sessions_dir": resolve_sessions_dir(env, sessions_dir),
        "max_steps": _resolve_int(
            ENV_MAX_STEPS, max_steps, env, default=DEFAULT_MAX_STEPS, minimum=0
        ),
        "max_context_tokens": _resolve_optional_int(
            ENV_MAX_CONTEXT_TOKENS, max_context_tokens, env, minimum=1
        ),
        "reserve_tokens": _resolve_int(
            ENV_RESERVE_TOKENS,
            reserve_tokens,
            env,
            default=DEFAULT_RESERVE_TOKENS,
            minimum=0,
        ),
    }

    try:
        provider_config = ProviderConfig(**values)
        return AppConfig(provider=provider_config, **budgets)
    except ValidationError as exc:
        raise ConfigError(
            f"Invalid configuration: {_format_validation_error(exc)}"
        ) from exc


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


def _parse_int(value: Any, env_name: str, *, minimum: int) -> int:
    try:
        parsed = int(str(value).strip(), 10)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{env_name} must be an integer.") from exc
    if parsed < minimum:
        raise ConfigError(f"{env_name} must be at least {minimum}.")
    return parsed


def _resolve_int(
    env_name: str,
    cli_value: int | str | None,
    environ: Mapping[str, str],
    *,
    default: int,
    minimum: int,
) -> int:
    value = cli_value if cli_value is not None else environ.get(env_name)
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    return _parse_int(value, env_name, minimum=minimum)


def _resolve_optional_int(
    env_name: str,
    cli_value: int | str | None,
    environ: Mapping[str, str],
    *,
    minimum: int,
) -> int | None:
    value = cli_value if cli_value is not None else environ.get(env_name)
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _parse_int(value, env_name, minimum=minimum)


def _format_validation_error(error: ValidationError) -> str:
    """Render a Pydantic validation error as a short, user-facing message."""
    messages = []
    for detail in error.errors():
        location = ".".join(str(part) for part in detail["loc"])
        messages.append(f"{location}: {detail['msg']}")
    return "; ".join(messages)
