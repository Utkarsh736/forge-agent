from __future__ import annotations

from collections.abc import Callable

import pytest

from forge_agent.config import ProviderConfig
from forge_agent.providers.fake import FakeProvider


class RecordingFakeProvider(FakeProvider):
    """Fake provider that also records the configuration used to build it."""

    def __init__(self) -> None:
        super().__init__()
        self.config: ProviderConfig | None = None


@pytest.fixture
def fake_provider() -> RecordingFakeProvider:
    return RecordingFakeProvider()


@pytest.fixture
def fake_provider_factory(
    fake_provider: RecordingFakeProvider,
) -> Callable[[ProviderConfig], RecordingFakeProvider]:
    def factory(config: ProviderConfig) -> RecordingFakeProvider:
        fake_provider.config = config
        return fake_provider

    return factory
