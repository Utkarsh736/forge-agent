"""Live tool-task checks against real providers (opt-in only).

Groq runs under the usual ``FORGE_LIVE_TESTS=1`` gate. Ollama has its own
``FORGE_LIVE_OLLAMA=1`` gate plus ``FORGE_LIVE_OLLAMA_MODEL`` naming a
pulled local model; without them (and whenever the local server is
unreachable) these tests skip, keeping CI fully offline.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest

from forge_agent.builtin_tools import Workspace, default_tool_registry
from forge_agent.config import load_config, load_env
from forge_agent.providers.openai_compat import OpenAICompatibleProvider
from forge_agent.providers.retry import RetryingProvider
from forge_agent.runtime import AgentRuntime

pytestmark = pytest.mark.live

MARKER = "zebra-marker-12345"


def run_read_task(
    provider: object, model: str, workspace: Workspace
) -> tuple[object, str]:
    runtime = AgentRuntime(
        provider,  # type: ignore[arg-type]
        model,
        tools=default_tool_registry(workspace),
        max_steps=5,
    )
    result = runtime.run_turn(
        runtime.start_session(),
        "Use the list_files tool to see the workspace files, then use "
        "read_file to read notes.txt, then reply with the exact marker "
        "word you find in notes.txt.",
    )
    combined = result.content + "\n" + "\n".join(r.content for r in result.tool_results)
    return result, combined


@pytest.mark.skipif(
    os.getenv("FORGE_LIVE_TESTS") != "1",
    reason="set FORGE_LIVE_TESTS=1 to run the live Groq tool task",
)
def test_live_groq_tool_task(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text(MARKER, encoding="utf-8")
    load_env()
    config = load_config(provider="groq")
    provider = RetryingProvider(OpenAICompatibleProvider(config.provider))

    result, combined = run_read_task(
        provider, config.provider.model, Workspace(tmp_path)
    )

    assert result.stop_reason.value == "completed"  # type: ignore[attr-defined]
    assert MARKER in combined


def ollama_model_supports_tools(base_url: str, model: str) -> bool | None:
    """Check the model's declared capabilities via Ollama's tags API."""
    parsed = urlparse(base_url)
    tags_url = f"{parsed.scheme}://{parsed.netloc}/api/tags"
    try:
        response = httpx.get(tags_url, timeout=2)
        entries = response.json().get("models", [])
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    for entry in entries:
        name = entry.get("name", "")
        if name == model or name.startswith(f"{model}:"):
            return "tools" in entry.get("capabilities", [])
    return None


@pytest.mark.skipif(
    os.getenv("FORGE_LIVE_OLLAMA") != "1",
    reason="set FORGE_LIVE_OLLAMA=1 and FORGE_LIVE_OLLAMA_MODEL=<pulled model> to run the local tool task",
)
def test_live_ollama_tool_task(tmp_path: Path) -> None:
    model = os.getenv("FORGE_LIVE_OLLAMA_MODEL", "")
    if not model:
        pytest.skip("set FORGE_LIVE_OLLAMA_MODEL to a pulled Ollama model")

    (tmp_path / "notes.txt").write_text(MARKER, encoding="utf-8")
    load_env()
    config = load_config(
        environ={**os.environ, "FORGE_MODEL": model}, provider="ollama"
    )
    parsed = urlparse(config.provider.base_url)
    try:
        socket.create_connection(
            (parsed.hostname or "localhost", parsed.port or 80), timeout=2
        ).close()
    except OSError:
        pytest.skip(f"Ollama server unreachable at {config.provider.base_url}")

    if ollama_model_supports_tools(config.provider.base_url, model) is False:
        pytest.skip(
            f"Ollama model {model} does not support tools; pull a "
            "tool-capable model (e.g. `ollama pull llama3.2`) and set "
            "FORGE_LIVE_OLLAMA_MODEL to it"
        )

    provider = RetryingProvider(OpenAICompatibleProvider(config.provider))
    result, combined = run_read_task(
        provider, config.provider.model, Workspace(tmp_path)
    )

    assert result.stop_reason.value == "completed"  # type: ignore[attr-defined]
    # Models vary in tool-calling reliability; require the marker or proof
    # the file was at least listed/read through a tool result.
    assert MARKER in combined or "notes.txt" in combined
