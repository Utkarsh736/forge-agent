from __future__ import annotations

import pytest

from forge_agent.messages import Message
from forge_agent.providers.base import ModelRequest, ProviderRateLimitError, Usage
from forge_agent.providers.fake import FakeProvider, text_response


def make_request(text: str = "hello") -> ModelRequest:
    return ModelRequest(
        model="test-model",
        messages=[Message(role="user", content=text)],
    )


def test_fake_provider_records_requests_and_returns_scripted_responses() -> None:
    first = text_response("first")
    second = text_response(
        "second",
        finish_reason="length",
        usage=Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3),
    )
    provider = FakeProvider([first, second])
    first_request = make_request("one")
    second_request = make_request("two")

    assert provider.generate(first_request) is first
    assert provider.generate(second_request) is second
    assert provider.requests == [first_request, second_request]


def test_fake_provider_returns_default_when_script_is_exhausted() -> None:
    default = text_response("default")
    provider = FakeProvider(default_response=default)

    assert provider.generate(make_request()) is default


def test_fake_provider_can_raise_scripted_errors() -> None:
    error = ProviderRateLimitError("slow down", status_code=429, retry_after=1)
    provider = FakeProvider([error])
    request = make_request()

    with pytest.raises(ProviderRateLimitError) as exc_info:
        provider.generate(request)

    assert exc_info.value is error
    assert provider.requests == [request]
