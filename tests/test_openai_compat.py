from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from forge_agent.config import ProviderConfig
from forge_agent.messages import Message
from forge_agent.providers.base import (
    ModelRequest,
    ModelResponse,
    ProviderAuthError,
    ProviderConnectionError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    Usage,
)
from forge_agent.providers.openai_compat import OpenAICompatibleProvider

BASE_URL = "https://api.example.test/v1"
Handler = Callable[[httpx.Request], httpx.Response]


def make_config() -> ProviderConfig:
    return ProviderConfig(
        name="test",
        base_url=BASE_URL,
        api_key="secret-key",
        model="config-model",
        timeout=10,
    )


def make_request() -> ModelRequest:
    return ModelRequest(
        model="request-model",
        messages=[
            Message(role="system", content="Be concise."),
            Message(role="user", content="Hello"),
        ],
        temperature=0.2,
        max_tokens=32,
    )


def generate(handler: Handler) -> ModelResponse:
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(make_config(), client=client)
        return provider.generate(make_request())


def completion_payload(content: str = "Hello!") -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }


def test_generate_sends_expected_request_and_parses_response() -> None:
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(200, json=completion_payload())

    response = generate(handler)
    request = captured["request"]

    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert request.headers["Authorization"] == "Bearer secret-key"
    assert json.loads(request.content) == {
        "model": "request-model",
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ],
        "temperature": 0.2,
        "max_tokens": 32,
    }

    assert response.message.role == "assistant"
    assert response.message.content == "Hello!"
    assert response.finish_reason == "stop"
    assert response.usage == Usage(
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
    )
    assert response.raw == completion_payload()


def test_optional_generation_fields_are_omitted_when_unset() -> None:
    captured: dict[str, httpx.Request] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["request"] = request
        return httpx.Response(200, json=completion_payload())

    request = ModelRequest(
        model="minimal-model",
        messages=[Message(role="user", content="Hi")],
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(make_config(), client=client)
        provider.generate(request)

    assert json.loads(captured["request"].content) == {
        "model": "minimal-model",
        "messages": [{"role": "user", "content": "Hi"}],
    }


@pytest.mark.parametrize("status_code", [401, 403])
def test_auth_status_maps_to_auth_error(status_code: int) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "unauthorized"})

    with pytest.raises(ProviderAuthError) as exc_info:
        generate(handler)

    assert exc_info.value.status_code == status_code


def test_rate_limit_maps_to_rate_limit_error_with_retry_after() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "2"},
            json={"error": "rate limited"},
        )

    with pytest.raises(ProviderRateLimitError) as exc_info:
        generate(handler)

    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == 2.0
    assert "Retry after 2 seconds" in str(exc_info.value)


def test_server_error_maps_to_response_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="upstream failure")

    with pytest.raises(ProviderResponseError) as exc_info:
        generate(handler)

    assert exc_info.value.status_code == 500
    assert "HTTP 500" in str(exc_info.value)


def test_timeout_maps_to_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ProviderTimeoutError):
        generate(handler)


def test_connection_failure_maps_to_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ProviderConnectionError):
        generate(handler)


def test_invalid_json_maps_to_response_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"{not-json",
            headers={"Content-Type": "application/json"},
        )

    with pytest.raises(ProviderResponseError, match="invalid JSON"):
        generate(handler)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{}]},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": 123}}]},
    ],
)
def test_unexpected_response_shape_maps_to_response_error(
    payload: dict[str, Any],
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with pytest.raises(ProviderResponseError, match="unexpected response shape"):
        generate(handler)


def test_injected_client_is_not_closed_by_provider() -> None:
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=completion_payload())
        )
    ) as client:
        provider = OpenAICompatibleProvider(make_config(), client=client)
        provider.close()

        assert not client.is_closed


def test_context_manager_returns_provider() -> None:
    provider = OpenAICompatibleProvider(make_config())

    with provider as entered:
        assert entered is provider

    assert provider._client.is_closed
