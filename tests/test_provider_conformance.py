"""One contract, every provider: the same assertions run against the fake
provider, the OpenAI-compatible adapter (over a mock transport), and the
retrying wrapper, so provider behavior cannot drift between backends.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from forge_agent.config import ProviderConfig
from forge_agent.messages import Message, ToolCall, ToolDefinition
from forge_agent.providers.base import (
    ModelRequest,
    ProviderRateLimitError,
    StreamingProvider,
    Usage,
    assemble_stream,
)
from forge_agent.providers.fake import FakeProvider, text_response, tool_call_response
from forge_agent.providers.openai_compat import OpenAICompatibleProvider
from forge_agent.providers.retry import RetryingProvider, RetryPolicy

KINDS = ["fake", "openai", "retrying-fake"]

ECHO = ToolCall(id="call-1", name="echo", arguments='{"text": "hi"}')
USAGE = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)


def make_request() -> ModelRequest:
    return ModelRequest(
        model="conformance-model",
        messages=[
            Message(role="system", content="Be concise."),
            Message(role="user", content="Hello"),
        ],
        tools=(ToolDefinition(name="echo", description="Repeat text"),),
    )


def text_payload() -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": "conformance hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": USAGE.model_dump(),
    }


def tool_payload() -> dict[str, Any]:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"text": "hi"}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": USAGE.model_dump(),
    }


def build(kind: str, payloads: list[Any]) -> tuple[Any, list[Any]]:
    """Return (provider, captured_requests); payloads are responses/errors."""
    captured: list[Any] = []
    if kind == "openai":
        # Callers pass both scripted responses and HTTP payloads; each
        # provider kind consumes only the representation meant for it.
        queue = [item for item in payloads if isinstance(item, (dict, httpx.Response))]

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            item = queue.pop(0)
            if isinstance(item, httpx.Response):
                return item
            return httpx.Response(200, json=item)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        config = ProviderConfig(
            name="test",
            base_url="https://api.example.test/v1",
            api_key="secret-key",
            model="conformance-model",
        )
        return OpenAICompatibleProvider(config, client=client), captured

    script = [item for item in payloads if not isinstance(item, (dict, httpx.Response))]
    fake = FakeProvider(script)
    if kind == "retrying-fake":
        return (
            RetryingProvider(
                fake, RetryPolicy(max_attempts=1), sleep=lambda _delay: None
            ),
            captured,
        )
    return fake, captured


def sent_requests(kind: str, provider: Any, captured: list[Any]) -> list[Any]:
    if kind == "openai":
        return [json.loads(request.content) for request in captured]
    inner = provider.inner if isinstance(provider, RetryingProvider) else provider
    return inner.requests


def test_streaming_is_a_separate_optional_capability() -> None:
    class GenerateOnly:
        def generate(self, request: ModelRequest):  # type: ignore[no-untyped-def]
            raise NotImplementedError

    assert isinstance(FakeProvider(), StreamingProvider)
    assert not isinstance(GenerateOnly(), StreamingProvider)


@pytest.mark.parametrize("kind", KINDS)
def test_text_response_contract(kind: str) -> None:
    provider, _ = build(
        kind,
        [text_response("conformance hello", usage=USAGE), text_payload()],
    )

    response = provider.generate(make_request())

    assert response.message.role == "assistant"
    assert response.message.content == "conformance hello"
    assert response.message.tool_calls == ()
    assert response.finish_reason == "stop"
    assert response.usage == USAGE


@pytest.mark.parametrize("kind", KINDS)
def test_tool_call_response_contract(kind: str) -> None:
    provider, _ = build(
        kind,
        [tool_call_response([ECHO], usage=USAGE), tool_payload()],
    )

    response = provider.generate(make_request())

    assert response.finish_reason == "tool_calls"
    assert response.tool_calls == (ECHO,)
    assert response.usage == USAGE


@pytest.mark.parametrize("kind", KINDS)
def test_request_contract(kind: str) -> None:
    provider, captured = build(
        kind,
        [text_response("conformance hello"), text_payload()],
    )
    request = make_request()

    provider.generate(request)
    sent = sent_requests(kind, provider, captured)[0]

    if kind == "openai":
        assert sent["model"] == "conformance-model"
        assert sent["messages"] == [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ]
        assert sent["tools"][0]["function"]["name"] == "echo"
        assert sent["tools"][0]["function"]["description"] == "Repeat text"
    else:
        assert sent == request


def text_sse_response() -> httpx.Response:
    lines = [
        '{"choices": [{"delta": {"content": "conformance hello"}, "finish_reason": "stop"}]}',
        '{"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}',
    ]
    content = "".join(f"data: {line}\n\n" for line in lines) + "data: [DONE]\n\n"
    return httpx.Response(
        200, content=content, headers={"Content-Type": "text/event-stream"}
    )


@pytest.mark.parametrize("kind", KINDS)
def test_streaming_contract(kind: str) -> None:
    provider, _ = build(
        kind,
        [
            text_response("conformance hello", usage=USAGE),
            text_sse_response(),
        ],
    )

    response = assemble_stream(provider.stream(make_request()))

    assert response.message.content == "conformance hello"
    assert response.finish_reason == "stop"
    assert response.usage == USAGE


@pytest.mark.parametrize("kind", KINDS)
def test_rate_limit_error_contract(kind: str) -> None:
    error = ProviderRateLimitError("limited", status_code=429, retry_after=2.0)
    responses: list[Any] = [
        error,
        httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "limited"}),
    ]
    provider, _ = build(kind, responses)

    with pytest.raises(ProviderRateLimitError) as exc_info:
        provider.generate(make_request())

    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after == 2.0
    assert exc_info.value.retryable
