from __future__ import annotations

import pytest

from forge_agent.messages import Message
from forge_agent.providers.base import (
    ModelRequest,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from forge_agent.providers.fake import FakeProvider, text_response
from forge_agent.providers.retry import RetryingProvider, RetryPolicy


def make_request() -> ModelRequest:
    return ModelRequest(
        model="test-model", messages=[Message(role="user", content="hi")]
    )


class SleepRecorder:
    def __init__(self) -> None:
        self.delays: list[float] = []

    def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def test_transient_failure_is_retried_until_success() -> None:
    inner = FakeProvider(
        [
            ProviderTimeoutError("slow"),
            ProviderTimeoutError("slow again"),
            text_response("ok"),
        ]
    )
    sleep = SleepRecorder()
    provider = RetryingProvider(
        inner, RetryPolicy(max_attempts=3, base_delay=0.1), sleep=sleep
    )

    response = provider.generate(make_request())

    assert response.message.content == "ok"
    assert len(inner.requests) == 3
    assert sleep.delays == [0.1, 0.2]


def test_gives_up_after_max_attempts_and_raises_last_error() -> None:
    error = ProviderTimeoutError("still slow")
    inner = FakeProvider([error, error, error, text_response("never reached")])
    sleep = SleepRecorder()
    provider = RetryingProvider(
        inner, RetryPolicy(max_attempts=3, base_delay=0.1), sleep=sleep
    )

    with pytest.raises(ProviderTimeoutError) as exc_info:
        provider.generate(make_request())

    assert exc_info.value is error
    assert len(inner.requests) == 3
    assert sleep.delays == [0.1, 0.2]


def test_retry_after_is_honored_and_capped() -> None:
    rate_limited = ProviderRateLimitError("limited", status_code=429, retry_after=5)
    inner = FakeProvider([rate_limited, text_response("ok")])
    sleep = SleepRecorder()
    provider = RetryingProvider(
        inner,
        RetryPolicy(max_attempts=2, base_delay=0.1, max_delay=2.0),
        sleep=sleep,
    )

    provider.generate(make_request())

    assert sleep.delays == [2.0]


def test_retryable_status_codes_retry_even_when_not_flagged() -> None:
    server_error = ProviderResponseError("upstream", status_code=503)
    inner = FakeProvider([server_error, text_response("ok")])
    sleep = SleepRecorder()
    provider = RetryingProvider(
        inner, RetryPolicy(max_attempts=2, base_delay=0.1), sleep=sleep
    )

    assert provider.generate(make_request()).message.content == "ok"
    assert sleep.delays == [0.1]


def test_auth_errors_are_not_retried() -> None:
    inner = FakeProvider(
        [ProviderAuthError("bad key", status_code=401), text_response("ok")]
    )
    sleep = SleepRecorder()
    provider = RetryingProvider(inner, sleep=sleep)

    with pytest.raises(ProviderAuthError):
        provider.generate(make_request())

    assert len(inner.requests) == 1
    assert sleep.delays == []


def test_client_errors_are_not_retried() -> None:
    inner = FakeProvider(
        [ProviderResponseError("bad request", status_code=400), text_response("ok")]
    )
    provider = RetryingProvider(inner, sleep=SleepRecorder())

    with pytest.raises(ProviderResponseError):
        provider.generate(make_request())

    assert len(inner.requests) == 1


def test_max_attempts_one_disables_retries() -> None:
    inner = FakeProvider([ProviderError("boom"), text_response("ok")])
    # plain ProviderError is not flagged retryable and has no status
    provider = RetryingProvider(
        inner, RetryPolicy(max_attempts=1), sleep=SleepRecorder()
    )

    with pytest.raises(ProviderError):
        provider.generate(make_request())
    assert len(inner.requests) == 1


def test_keyboard_interrupt_is_not_swallowed() -> None:
    class InterruptingProvider:
        def generate(self, request: ModelRequest):  # type: ignore[no-untyped-def]
            raise KeyboardInterrupt

    provider = RetryingProvider(
        InterruptingProvider(),
        sleep=SleepRecorder(),  # type: ignore[arg-type]
    )

    with pytest.raises(KeyboardInterrupt):
        provider.generate(make_request())


def test_policy_validation() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError, match="base_delay"):
        RetryPolicy(base_delay=-1)
    with pytest.raises(ValueError, match="multiplier"):
        RetryPolicy(multiplier=0.5)


def test_delay_for_uses_exponential_backoff_without_retry_after() -> None:
    policy = RetryPolicy(base_delay=1.0, max_delay=10.0, multiplier=3.0)
    error = ProviderTimeoutError("slow")

    assert policy.delay_for(1, error) == 1.0
    assert policy.delay_for(2, error) == 3.0
    assert policy.delay_for(3, error) == 9.0
    assert policy.delay_for(4, error) == 10.0


def test_jitter_is_applied() -> None:
    policy = RetryPolicy(base_delay=1.0, jitter=lambda delay: delay / 2)

    assert policy.delay_for(1, ProviderTimeoutError("slow")) == 0.5


def test_jitter_cannot_exceed_max_delay() -> None:
    policy = RetryPolicy(base_delay=1.0, max_delay=2.0, jitter=lambda delay: delay * 10)
    rate_limited = ProviderRateLimitError("limited", status_code=429, retry_after=1.5)

    assert policy.delay_for(1, ProviderTimeoutError("slow")) == 2.0
    assert policy.delay_for(1, rate_limited) == 2.0


def test_negative_jitter_clamps_to_zero() -> None:
    policy = RetryPolicy(base_delay=1.0, jitter=lambda delay: -5.0)

    assert policy.delay_for(1, ProviderTimeoutError("slow")) == 0.0


def test_stream_retries_before_first_chunk() -> None:
    inner = FakeProvider([ProviderTimeoutError("slow"), text_response("streamed")])
    sleep = SleepRecorder()
    provider = RetryingProvider(
        inner, RetryPolicy(max_attempts=2, base_delay=0.1), sleep=sleep
    )

    chunks = list(provider.stream(make_request()))

    assert [chunk.content for chunk in chunks] == ["streamed"]
    assert sleep.delays == [0.1]
    assert len(inner.requests) == 2


def test_stream_does_not_retry_mid_stream() -> None:
    calls = {"count": 0}

    from forge_agent.providers.base import StreamChunk

    class FailingStream:
        def stream(self, request):  # type: ignore[no-untyped-def]
            calls["count"] += 1
            yield StreamChunk(content="partial")
            raise ProviderTimeoutError("died mid-stream")

    sleep = SleepRecorder()
    provider = RetryingProvider(
        FailingStream(),
        RetryPolicy(max_attempts=3, base_delay=0.1),
        sleep=sleep,  # type: ignore[arg-type]
    )

    with pytest.raises(ProviderTimeoutError):
        list(provider.stream(make_request()))

    assert calls["count"] == 1
    assert sleep.delays == []


def test_close_delegates_to_inner() -> None:
    closed: list[bool] = []

    class Closable(FakeProvider):
        def close(self) -> None:
            closed.append(True)

    provider = RetryingProvider(Closable())
    provider.close()

    assert closed == [True]
