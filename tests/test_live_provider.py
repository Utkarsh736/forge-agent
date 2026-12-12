from __future__ import annotations

import os

import pytest

from forge_agent.config import load_config, load_env
from forge_agent.messages import Message
from forge_agent.providers.base import ModelRequest
from forge_agent.providers.openai_compat import OpenAICompatibleProvider

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("FORGE_LIVE_TESTS") != "1",
        reason="set FORGE_LIVE_TESTS=1 to run live provider tests",
    ),
]


def test_live_provider_smoke() -> None:
    load_env()
    config = load_config()
    request = ModelRequest(
        model=config.provider.model,
        messages=[Message(role="user", content="Reply with exactly: pong")],
    )

    with OpenAICompatibleProvider(config.provider) as provider:
        response = provider.generate(request)

    assert response.message.role == "assistant"
    assert response.message.content.strip()
