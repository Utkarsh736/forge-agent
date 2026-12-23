"""Provider contracts, request/response models, and error taxonomy."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from forge_agent.messages import Message, ToolCall, ToolDefinition


class ProviderError(RuntimeError):
    """Base class for provider failures.

    ``status_code`` and ``retry_after`` are retained so a future retry layer can
    make decisions without changing the provider contract.
    """

    retryable = False

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class ProviderAuthError(ProviderError):
    """Authentication or authorization failed (HTTP 401/403)."""


class ProviderRateLimitError(ProviderError):
    """The provider rejected the request because of rate limiting (HTTP 429)."""

    retryable = True


class ProviderTimeoutError(ProviderError):
    """The provider did not respond within the configured timeout."""

    retryable = True


class ProviderResponseError(ProviderError):
    """The provider returned an error status or an unexpected response shape."""


class ProviderConnectionError(ProviderError):
    """The provider could not be reached because of a transport failure."""

    retryable = True


class Usage(BaseModel):
    """Token usage reported by a provider."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ModelRequest(BaseModel):
    """A provider-neutral generation request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    tools: tuple[ToolDefinition, ...] = ()


class ModelResponse(BaseModel):
    """A provider-neutral response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message: Message
    finish_reason: str | None = None
    usage: Usage | None = None
    raw: dict[str, Any] | None = Field(default=None, repr=False)

    @property
    def tool_calls(self) -> tuple[ToolCall, ...]:
        """Tool calls on the assistant message, if the model requested any."""
        return self.message.tool_calls


class Provider(Protocol):
    """Interface implemented by every model provider."""

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response for a normalized request."""
        ...


__all__ = [
    "ModelRequest",
    "ModelResponse",
    "Provider",
    "ProviderAuthError",
    "ProviderConnectionError",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "Usage",
]
