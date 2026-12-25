"""Provider contracts, request/response models, and error taxonomy."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, Protocol, runtime_checkable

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


class ToolCallDelta(BaseModel):
    """One streamed fragment of a tool call, identified by ``index``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    id: str | None = None
    name: str | None = None
    arguments: str = ""


class StreamChunk(BaseModel):
    """One streamed piece of a response; see :func:`assemble_stream`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = ""
    tool_calls: tuple[ToolCallDelta, ...] = ()
    finish_reason: str | None = None
    usage: Usage | None = None


def assemble_stream(chunks: Iterable[StreamChunk]) -> ModelResponse:
    """Fold streamed chunks into the equivalent complete response.

    Content deltas concatenate; tool-call deltas accumulate by index with
    argument fragments joined in arrival order.
    """
    content_parts: list[str] = []
    calls: dict[int, list[Any]] = {}
    finish_reason: str | None = None
    usage: Usage | None = None

    for chunk in chunks:
        content_parts.append(chunk.content)
        if chunk.finish_reason is not None:
            finish_reason = chunk.finish_reason
        if chunk.usage is not None:
            usage = chunk.usage
        for delta in chunk.tool_calls:
            entry = calls.setdefault(delta.index, [None, None, []])
            if delta.id is not None:
                entry[0] = delta.id
            if delta.name is not None:
                entry[1] = delta.name
            entry[2].append(delta.arguments)

    tool_calls: list[ToolCall] = []
    for index in sorted(calls):
        call_id, name, parts = calls[index]
        if not call_id or not name:
            raise ProviderResponseError(
                f"Streamed tool call at index {index} is missing its id or name."
            )
        tool_calls.append(ToolCall(id=call_id, name=name, arguments="".join(parts)))

    return ModelResponse(
        message=Message(
            role="assistant",
            content="".join(content_parts),
            tool_calls=tuple(tool_calls),
        ),
        finish_reason=finish_reason,
        usage=usage,
    )


class Provider(Protocol):
    """Interface implemented by every model provider."""

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response for a normalized request."""
        ...


@runtime_checkable
class StreamingProvider(Protocol):
    """Optional capability: a provider that can also stream responses.

    Streaming is deliberately not part of :class:`Provider`: a provider
    conforms with ``generate`` alone, and callers that want streaming
    check for this protocol (``isinstance(provider, StreamingProvider)``)
    and fall back to ``generate`` when it is absent.
    """

    def stream(self, request: ModelRequest) -> Iterator[StreamChunk]:
        """Yield the response for a request as streamed chunks."""
        ...


__all__ = [
    "ModelRequest",
    "ModelResponse",
    "Provider",
    "StreamingProvider",
    "StreamChunk",
    "ToolCallDelta",
    "assemble_stream",
    "ProviderAuthError",
    "ProviderConnectionError",
    "ProviderError",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "Usage",
]
