"""Bounded retries for transient provider failures.

:class:`RetryingProvider` wraps any provider and re-runs a failed request
only when the failure looks transient: errors flagged ``retryable`` by the
taxonomy (rate limit, timeout, connection) or retryable HTTP statuses
(408/409/425/429 and 5xx). Authentication and other client errors are
raised immediately. Delays honor the provider's ``retry_after`` hint when
present, otherwise exponential backoff, always capped at ``max_delay``.
``KeyboardInterrupt`` is never swallowed, so cancellation still works.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Self

from forge_agent.providers.base import (
    ModelRequest,
    ModelResponse,
    Provider,
    ProviderError,
    StreamChunk,
)

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429})


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How many attempts to make and how long to wait between them."""

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 30.0
    multiplier: float = 2.0
    jitter: Callable[[float], float] | None = None

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if self.base_delay < 0:
            raise ValueError("base_delay must not be negative")
        if self.max_delay < 0:
            raise ValueError("max_delay must not be negative")
        if self.multiplier < 1:
            raise ValueError("multiplier must be at least 1")

    def should_retry(self, error: ProviderError) -> bool:
        if error.retryable:
            return True
        status = error.status_code
        return status is not None and (
            status in _RETRYABLE_STATUS_CODES or 500 <= status <= 599
        )

    def delay_for(self, attempt: int, error: ProviderError) -> float:
        """Seconds to wait after failure number ``attempt`` (1-based)."""
        if error.retry_after is not None:
            delay = min(max(0.0, error.retry_after), self.max_delay)
        else:
            delay = min(
                self.max_delay,
                self.base_delay * self.multiplier ** max(0, attempt - 1),
            )
        if self.jitter is not None:
            delay = min(self.max_delay, max(0.0, self.jitter(delay)))
        return delay


class RetryingProvider:
    """Retry transient failures with a :class:`RetryPolicy`."""

    def __init__(
        self,
        inner: Provider,
        policy: RetryPolicy | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self.policy = policy or RetryPolicy()
        self._sleep = sleep

    @property
    def inner(self) -> Provider:
        return self._inner

    def generate(self, request: ModelRequest) -> ModelResponse:
        attempt = 0
        while True:
            attempt += 1
            try:
                return self._inner.generate(request)
            except ProviderError as exc:
                if attempt >= self.policy.max_attempts or not self.policy.should_retry(
                    exc
                ):
                    raise
                delay = self.policy.delay_for(attempt, exc)
                if delay > 0:
                    self._sleep(delay)

    def stream(self, request: ModelRequest) -> Iterator[StreamChunk]:
        """Stream with retries only before the first chunk is yielded.

        Once output has started, a mid-stream failure propagates instead
        of restarting (which would duplicate already-shown output).
        """
        inner_stream = getattr(self._inner, "stream", None)
        if not callable(inner_stream):
            raise NotImplementedError("provider does not support streaming")

        attempt = 0
        while True:
            attempt += 1
            iterator = iter(inner_stream(request))
            try:
                first = next(iterator)
            except StopIteration:
                return
            except ProviderError as exc:
                if attempt >= self.policy.max_attempts or not self.policy.should_retry(
                    exc
                ):
                    raise
                delay = self.policy.delay_for(attempt, exc)
                if delay > 0:
                    self._sleep(delay)
                continue
            yield first
            yield from iterator
            return

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = ["RetryPolicy", "RetryingProvider"]
