"""Application configuration loaded and validated at the composition root."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_TIMEOUT = 60.0
ENV_API_KEY = "GROQ_API_KEY"
ENV_MODEL = "GROQ_MODEL"
ENV_TIMEOUT = "GROQ_TIMEOUT"

_ENV_LOADED = False


class ConfigError(RuntimeError):
    """Raised when application configuration cannot be loaded or is invalid."""


class ProviderConfig(BaseModel):
    """Validated settings for the model provider."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    api_key: str = Field(repr=False)
    model: str
    timeout: float = Field(default=DEFAULT_TIMEOUT, gt=0, allow_inf_nan=False)

    @field_validator("api_key", "model", mode="before")
    @classmethod
    def _strip_required_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("must not be blank")
        return value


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
    api_key: str | None = None,
    model: str | None = None,
    timeout: float | str | None = None,
) -> AppConfig:
    """Build validated configuration.

    Precedence is explicit: CLI override, then environment (which includes values
    loaded from ``.env``), then the built-in default where one exists.
    """
    env = os.environ if environ is None else environ

    values = {
        "api_key": _required_text(ENV_API_KEY, api_key, env),
        "model": _required_text(ENV_MODEL, model, env),
        "timeout": _resolve_timeout(timeout, env),
    }

    try:
        provider = ProviderConfig(**values)
    except ValidationError as exc:
        raise ConfigError(
            f"Invalid configuration: {_format_validation_error(exc)}"
        ) from exc

    return AppConfig(provider=provider)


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
) -> float:
    value = cli_value if cli_value is not None else environ.get(ENV_TIMEOUT)

    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_TIMEOUT

    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{ENV_TIMEOUT} must be a number of seconds.") from exc

    if not math.isfinite(timeout) or timeout <= 0:
        raise ConfigError(f"{ENV_TIMEOUT} must be greater than 0.")

    return timeout


def _format_validation_error(error: ValidationError) -> str:
    """Render a Pydantic validation error as a short, user-facing message."""
    messages = []
    for detail in error.errors():
        location = ".".join(str(part) for part in detail["loc"])
        messages.append(f"{location}: {detail['msg']}")
    return "; ".join(messages)
