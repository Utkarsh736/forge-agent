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
DEFAULT_MAX_RETRIES = 2
ENV_PROVIDER = "FORGE_PROVIDER"
ENV_BASE_URL = "FORGE_BASE_URL"
ENV_API_KEY = "FORGE_API_KEY"
ENV_MODEL = "FORGE_MODEL"
ENV_TIMEOUT = "FORGE_TIMEOUT"
ENV_SESSIONS_DIR = "FORGE_SESSIONS_DIR"
ENV_MAX_STEPS = "FORGE_MAX_STEPS"
ENV_MAX_CONTEXT_TOKENS = "FORGE_MAX_CONTEXT_TOKENS"
ENV_RESERVE_TOKENS = "FORGE_RESERVE_TOKENS"
ENV_MAX_RETRIES = "FORGE_MAX_RETRIES"
ENV_DATABASE_URL = "FORGE_DATABASE_URL"
ENV_DATABASE_URL_FALLBACK = "DATABASE_URL"
ENV_API_TOKEN = "FORGE_API_TOKEN"
ENV_HOST = "FORGE_HOST"
ENV_PORT = "FORGE_PORT"

_ENV_LOADED = False


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """Environment and endpoint defaults for a provider family.

    The ``*_env`` names are preset-specific fallbacks: the provider-neutral
    ``FORGE_API_KEY``/``FORGE_MODEL``/``FORGE_TIMEOUT`` variables take
    precedence over them, so configuration never depends on one vendor's
    variable names. Local presets may not require an API key and may ship
    a default model.
    """

    name: str
    base_url: str
    api_key_env: str
    model_env: str
    timeout_env: str
    requires_api_key: bool = True
    default_model: str | None = None


PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "groq": ProviderPreset(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        model_env="GROQ_MODEL",
        timeout_env="GROQ_TIMEOUT",
    ),
    "ollama": ProviderPreset(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        model_env="OLLAMA_MODEL",
        timeout_env="OLLAMA_TIMEOUT",
        requires_api_key=False,
        default_model="llama3.2",
    ),
}


class ConfigError(RuntimeError):
    """Raised when application configuration cannot be loaded or is invalid."""


class ProviderConfig(BaseModel):
    """Validated settings for an OpenAI-compatible provider."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    name: str
    base_url: str
    # Optional: local inference servers commonly need no key at all.
    api_key: SecretStr | None = Field(default=None, repr=False)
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
            value = value.strip() or None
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
    max_retries: int = Field(default=DEFAULT_MAX_RETRIES, ge=0)
    # None means the local JSON file store; a URL selects PostgreSQL.
    database_url: str | None = Field(default=None, repr=False)
    api_token: SecretStr | None = Field(default=None, repr=False)
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)

    @field_validator("api_token", mode="before")
    @classmethod
    def _strip_token(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip() or None
        return value

    @field_validator("host", mode="before")
    @classmethod
    def _strip_host(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip() or "127.0.0.1"
        return value

    @model_validator(mode="after")
    def _check_reserve(self) -> AppConfig:
        if (
            self.max_context_tokens is not None
            and self.reserve_tokens >= self.max_context_tokens
        ):
            raise ValueError("reserve_tokens must be less than max_context_tokens")
        return self


def resolve_database_url(
    environ: Mapping[str, str] | None = None,
    cli_value: str | None = None,
) -> str | None:
    """Postgres URL by precedence: CLI, ``FORGE_DATABASE_URL``, ``DATABASE_URL``."""
    env = os.environ if environ is None else environ
    if cli_value is not None and cli_value.strip():
        return cli_value.strip()
    found = _first_env_text(env, ENV_DATABASE_URL, ENV_DATABASE_URL_FALLBACK)
    return found[0] if found is not None else None


def _resolve_api_token(cli_value: str | None, environ: Mapping[str, str]) -> str | None:
    if cli_value is not None and cli_value.strip():
        return cli_value.strip()
    found = _first_env_text(environ, ENV_API_TOKEN)
    return found[0] if found is not None else None


def _resolve_host(cli_value: str | None, environ: Mapping[str, str]) -> str:
    if cli_value is not None and cli_value.strip():
        return cli_value.strip()
    found = _first_env_text(environ, ENV_HOST)
    return found[0] if found is not None else "127.0.0.1"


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
    max_retries: int | str | None = None,
    database_url: str | None = None,
    api_token: str | None = None,
    host: str | None = None,
    port: int | str | None = None,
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
        "api_key": _resolve_api_key(preset, api_key, env),
        "model": _resolve_model(preset, model, env),
        "timeout": _resolve_timeout(timeout, env, preset),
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
        "max_retries": _resolve_int(
            ENV_MAX_RETRIES,
            max_retries,
            env,
            default=DEFAULT_MAX_RETRIES,
            minimum=0,
        ),
        "database_url": resolve_database_url(env, database_url),
        "api_token": _resolve_api_token(api_token, env),
        "host": _resolve_host(host, env),
        "port": _resolve_int(ENV_PORT, port, env, default=8000, minimum=1),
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


def _first_env_text(
    environ: Mapping[str, str],
    *names: str,
) -> tuple[str, str] | None:
    """First non-blank environment value, with the variable it came from."""
    for name in names:
        value = environ.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip(), name
    return None


def _resolve_api_key(
    preset: ProviderPreset,
    cli_value: str | None,
    environ: Mapping[str, str],
) -> str | None:
    if cli_value is not None and cli_value.strip():
        return cli_value.strip()
    found = _first_env_text(environ, ENV_API_KEY, preset.api_key_env)
    if found is not None:
        return found[0]
    if preset.requires_api_key:
        raise ConfigError(
            f"{preset.api_key_env} is not set. Add {ENV_API_KEY}=... or "
            f"{preset.api_key_env}=... to .env or export it."
        )
    return None


def _resolve_model(
    preset: ProviderPreset,
    cli_value: str | None,
    environ: Mapping[str, str],
) -> str:
    if cli_value is not None and cli_value.strip():
        return cli_value.strip()
    found = _first_env_text(environ, ENV_MODEL, preset.model_env)
    if found is not None:
        return found[0]
    if preset.default_model is not None:
        return preset.default_model
    raise ConfigError(
        f"{preset.model_env} is not set. Add {ENV_MODEL}=... or "
        f"{preset.model_env}=... to .env or export it."
    )


def _resolve_timeout(
    cli_value: float | str | None,
    environ: Mapping[str, str],
    preset: ProviderPreset,
) -> float:
    source = ENV_TIMEOUT
    value: Any = cli_value
    if value is None:
        found = _first_env_text(environ, ENV_TIMEOUT, preset.timeout_env)
        if found is None:
            return DEFAULT_TIMEOUT
        value, source = found

    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{source} must be a number of seconds.") from exc

    if not math.isfinite(timeout) or timeout <= 0:
        raise ConfigError(f"{source} must be greater than 0.")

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
