"""HTTPX adapter for OpenAI-compatible chat-completions APIs."""

from __future__ import annotations

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Self

import httpx
from pydantic import BaseModel, Field, ValidationError

from forge_agent.config import ProviderConfig
from forge_agent.messages import Message, ToolCall
from forge_agent.providers.base import (
    ModelRequest,
    ModelResponse,
    ProviderAuthError,
    ProviderConnectionError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    Usage,
)

_MAX_ERROR_DETAIL = 500


class _OpenAIFunctionCall(BaseModel):
    name: str = Field(min_length=1)
    arguments: str | dict[str, Any] = "{}"


class _OpenAIToolCall(BaseModel):
    id: str = Field(min_length=1)
    function: _OpenAIFunctionCall


class _OpenAIMessage(BaseModel):
    # Nullable but required: providers send null content on tool-call replies,
    # while a message with no content field at all is a malformed response.
    content: str | None
    tool_calls: list[_OpenAIToolCall] | None = None


class _OpenAIChoice(BaseModel):
    message: _OpenAIMessage
    finish_reason: str | None = None


class _OpenAICompletion(BaseModel):
    choices: list[_OpenAIChoice] = Field(min_length=1)
    usage: Usage | None = None


class OpenAICompatibleProvider:
    """Provider adapter for OpenAI-compatible chat-completions endpoints.

    The provider owns its HTTP client unless one is injected. An injected client
    remains owned by the caller and is not closed by :meth:`close`.
    """

    def __init__(
        self,
        config: ProviderConfig,
        client: httpx.Client | None = None,
    ) -> None:
        self._config = config
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=config.timeout)
        self._endpoint = f"{config.base_url.rstrip('/')}/chat/completions"

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a response from the configured endpoint."""
        try:
            response = self._client.post(
                self._endpoint,
                headers=self._headers(),
                json=self._build_payload(request),
                timeout=self._config.timeout,
            )
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("Provider request timed out.") from exc
        except httpx.HTTPStatusError as exc:
            raise _status_error(exc.response) from exc
        except httpx.RequestError as exc:
            raise ProviderConnectionError(
                f"Could not connect to provider: {exc}"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderResponseError("Provider returned invalid JSON.") from exc

        try:
            completion = _OpenAICompletion.model_validate(data)
        except ValidationError as exc:
            raise ProviderResponseError(
                "Provider returned an unexpected response shape."
            ) from exc

        choice = completion.choices[0]
        return ModelResponse(
            message=Message(
                role="assistant",
                content=choice.message.content or "",
                tool_calls=tuple(
                    ToolCall(
                        id=call.id,
                        name=call.function.name,
                        arguments=call.function.arguments,
                    )
                    for call in choice.message.tool_calls or ()
                ),
            ),
            finish_reason=choice.finish_reason,
            usage=completion.usage,
            raw=data,
        )

    def _headers(self) -> dict[str, str]:
        # Local inference servers commonly run without any API key.
        if self._config.api_key is None:
            return {}
        api_key = self._config.api_key.get_secret_value()
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}

    @staticmethod
    def _serialize_message(message: Message) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.name is not None:
            payload["name"] = message.name
        if message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in message.tool_calls
            ]
        return payload

    @classmethod
    def _build_payload(cls, request: ModelRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [
                cls._serialize_message(message) for message in request.messages
            ],
        }

        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": definition.name,
                        **(
                            {"description": definition.description}
                            if definition.description
                            else {}
                        ),
                        "parameters": definition.parameters,
                    },
                }
                for definition in request.tools
            ]

        return payload

    def close(self) -> None:
        """Close the underlying client when this provider owns it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _status_error(response: httpx.Response) -> ProviderError:
    status_code = response.status_code

    if status_code in (401, 403):
        return ProviderAuthError(
            f"Provider authentication failed (HTTP {status_code}). Check your API key.",
            status_code=status_code,
        )

    if status_code == 429:
        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        message = f"Provider rate limit exceeded (HTTP {status_code})."
        if retry_after is not None:
            message = f"{message} Retry after {retry_after:g} seconds."
        return ProviderRateLimitError(
            message,
            status_code=status_code,
            retry_after=retry_after,
        )

    detail = response.text.strip()
    if len(detail) > _MAX_ERROR_DETAIL:
        detail = f"{detail[:_MAX_ERROR_DETAIL]}..."
    if detail:
        message = f"Provider returned HTTP {status_code}: {detail}"
    else:
        message = f"Provider returned HTTP {status_code}."

    return ProviderResponseError(message, status_code=status_code)


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None

    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None

    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)

    return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())


__all__ = ["OpenAICompatibleProvider"]
