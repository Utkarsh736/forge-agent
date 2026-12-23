"""Scripted in-memory provider for tests and local experiments."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Self

from forge_agent.messages import Message, ToolCall
from forge_agent.providers.base import (
    ModelRequest,
    ModelResponse,
    ProviderError,
    Usage,
)


def text_response(
    text: str,
    *,
    finish_reason: str = "stop",
    usage: Usage | None = None,
) -> ModelResponse:
    """Build a normalized assistant response containing plain text."""
    return ModelResponse(
        message=Message(role="assistant", content=text),
        finish_reason=finish_reason,
        usage=usage,
    )


def tool_call_response(
    tool_calls: Iterable[ToolCall],
    *,
    content: str = "",
    finish_reason: str = "tool_calls",
    usage: Usage | None = None,
) -> ModelResponse:
    """Build a normalized assistant response that asks for tool calls."""
    return ModelResponse(
        message=Message(
            role="assistant",
            content=content,
            tool_calls=tuple(tool_calls),
        ),
        finish_reason=finish_reason,
        usage=usage,
    )


class FakeProvider:
    """Return scripted responses while recording every request.

    Scripted items are consumed in order. When the script is exhausted, the
    default response is returned. A scripted :class:`ProviderError` is raised,
    which makes failure paths easy to test without HTTP.
    """

    def __init__(
        self,
        responses: Iterable[ModelResponse | ProviderError] | None = None,
        *,
        default_response: ModelResponse | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.default_response = default_response or text_response("fake response")
        self.requests: list[ModelRequest] = []

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)

        if not self.responses:
            return self.default_response

        result = self.responses.pop(0)
        if isinstance(result, ProviderError):
            raise result
        return result

    def close(self) -> None:
        """Match the provider lifecycle API; the fake owns no resources."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = ["FakeProvider", "text_response", "tool_call_response"]
