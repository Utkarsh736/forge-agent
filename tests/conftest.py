from __future__ import annotations

from collections.abc import Callable

import pytest

from forge_agent.config import ProviderConfig


class FakeProvider:
    """Provider double that records prompts instead of making network calls."""

    def __init__(
        self,
        response: str = "fake response",
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.prompts: list[str] = []
        self.config: ProviderConfig | None = None

    def ask(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def fake_provider_factory(
    fake_provider: FakeProvider,
) -> Callable[[ProviderConfig], FakeProvider]:
    def factory(config: ProviderConfig) -> FakeProvider:
        fake_provider.config = config
        return fake_provider

    return factory
