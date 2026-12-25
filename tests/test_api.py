from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

from forge_agent.api import AgentService, create_server
from forge_agent.messages import ToolCall
from forge_agent.providers.base import ModelRequest, ModelResponse, ProviderError, Usage
from forge_agent.providers.fake import FakeProvider, text_response, tool_call_response
from forge_agent.runtime import StopReason
from forge_agent.sessions import FileSessionStore
from forge_agent.tools import FunctionTool, ToolRegistry


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


def start_server(
    tmp_path: Path, provider: FakeProvider, *, api_token: str | None = None
) -> tuple[str, AgentService, Any]:
    repository = FileSessionStore(tmp_path / "sessions")
    service = AgentService(provider, "test-model", repository)
    server = create_server(service, "127.0.0.1", 0, api_token=api_token)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    return f"http://127.0.0.1:{port}", service, server


@pytest.fixture
def api(
    tmp_path: Path, provider: FakeProvider
) -> tuple[str, AgentService, FakeProvider]:
    base, service, server = start_server(tmp_path, provider)
    yield base, service, provider
    server.shutdown()
    server.server_close()


def test_health_endpoints(api: tuple[str, AgentService, FakeProvider]) -> None:
    base, _, _ = api
    with httpx.Client(base_url=base) as client:
        health = client.get("/healthz")
        ready = client.get("/readyz")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["connectors"]["session-repository"]["status"] == "ok"


def test_session_crud_and_turn(api: tuple[str, AgentService, FakeProvider]) -> None:
    base, _, provider = api
    provider.responses.append(
        text_response(
            "hello back",
            usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        )
    )
    with httpx.Client(base_url=base) as client:
        created = client.post("/sessions", json={"session_id": "work-1"})
        assert created.status_code == 201
        assert created.json()["id"] == "work-1"

        again = client.post("/sessions", json={"session_id": "work-1"})
        assert again.status_code == 200

        listing = client.get("/sessions")
        assert [s["id"] for s in listing.json()["sessions"]] == ["work-1"]

        turn = client.post("/sessions/work-1/turns", json={"content": "hello"})
        assert turn.status_code == 200
        body = turn.json()
        assert body["stop_reason"] == "completed"
        assert body["content"] == "hello back"
        assert body["usage"]["total_tokens"] == 5

        fetched = client.get("/sessions/work-1").json()
        assert [m["role"] for m in fetched["messages"]] == [
            "system",
            "user",
            "assistant",
        ]
        assert fetched["turns"][0]["stop_reason"] == "completed"
        assert fetched["turns"][0]["total_tokens"] == 5

        deleted = client.delete("/sessions/work-1")
        assert deleted.status_code == 204
        assert client.get("/sessions/work-1").status_code == 404


def test_generated_session_id_and_validation(
    api: tuple[str, AgentService, FakeProvider],
) -> None:
    base, _, _ = api
    with httpx.Client(base_url=base) as client:
        created = client.post("/sessions", json={})
        assert created.status_code == 201
        assert created.json()["id"]

        bad = client.post("/sessions", json={"session_id": "../escape"})
        assert bad.status_code == 400

        blank_turn = client.post(
            f"/sessions/{created.json()['id']}/turns", json={"content": "  "}
        )
        assert blank_turn.status_code == 400

        missing_turn = client.post("/sessions/nope/turns", json={"content": "hi"})
        assert missing_turn.status_code == 404

        unknown = client.get("/nope")
        assert unknown.status_code == 404


def test_failed_turn_is_returned_and_persisted(
    api: tuple[str, AgentService, FakeProvider],
) -> None:
    base, _, provider = api
    provider.responses.append(ProviderError("model unavailable"))
    with httpx.Client(base_url=base) as client:
        client.post("/sessions", json={"session_id": "job-1"})
        turn = client.post("/sessions/job-1/turns", json={"content": "hello"})
        assert turn.status_code == 200
        assert turn.json()["stop_reason"] == "provider_error"

        fetched = client.get("/sessions/job-1").json()
        assert fetched["turns"][0]["stop_reason"] == "provider_error"
        assert [m["role"] for m in fetched["messages"]] == ["system", "user"]


def test_streamed_turn_uses_sse(api: tuple[str, AgentService, FakeProvider]) -> None:
    base, _, provider = api
    provider.responses.append(text_response("streamed hello"))
    with httpx.Client(base_url=base) as client:
        client.post("/sessions", json={"session_id": "stream-1"})
        with client.stream(
            "POST",
            "/sessions/stream-1/turns",
            json={"content": "hi", "stream": True},
            headers={"Accept": "text/event-stream"},
        ) as response:
            assert response.status_code == 200
            assert response.headers["Content-Type"] == "text/event-stream"
            body = response.read().decode()

    assert "event: text_delta" in body
    assert "streamed hello" in body
    assert "event: turn_completed" in body
    assert '"stop_reason": "completed"' in body


def test_cancel_inactive_session(api: tuple[str, AgentService, FakeProvider]) -> None:
    base, _, _ = api
    with httpx.Client(base_url=base) as client:
        client.post("/sessions", json={"session_id": "idle-1"})
        response = client.post("/sessions/idle-1/cancel")
        assert response.status_code == 200
        assert response.json() == {
            "session_id": "idle-1",
            "active": False,
            "cancelling": False,
        }


def test_api_token_required(tmp_path: Path, provider: FakeProvider) -> None:
    base, _service, server = start_server(tmp_path, provider, api_token="s3cret")
    try:
        with httpx.Client(base_url=base) as client:
            assert client.get("/healthz").status_code == 200
            assert client.get("/sessions").status_code == 401
            assert (
                client.get(
                    "/sessions", headers={"Authorization": "Bearer wrong"}
                ).status_code
                == 401
            )
            assert (
                client.get(
                    "/sessions", headers={"Authorization": "Bearer s3cret"}
                ).status_code
                == 200
            )
    finally:
        server.shutdown()
        server.server_close()


def test_cancel_active_turn_skips_tool_execution(tmp_path: Path) -> None:
    release = threading.Event()
    seen: list[Mapping[str, Any]] = []

    class BlockingProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            release.wait(timeout=10)
            return tool_call_response(
                [ToolCall(id="call-1", name="echo", arguments='{"text": "hi"}')]
            )

    def echo(arguments: Mapping[str, Any]) -> str:
        seen.append(arguments)
        return "should not run"

    repository = FileSessionStore(tmp_path / "sessions")
    service = AgentService(
        BlockingProvider(),  # type: ignore[arg-type]
        "test-model",
        repository,
        tools=ToolRegistry([FunctionTool("echo", echo)]),
    )
    service.create_session("cancel-1")
    outcome: dict[str, Any] = {}

    def run() -> None:
        outcome["result"] = service.run_turn("cancel-1", "echo hi")

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert service.is_active("cancel-1")
        assert service.cancel("cancel-1") is True
    finally:
        release.set()
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert outcome["result"].stop_reason is StopReason.CANCELLED
    assert seen == []
    assert not service.is_active("cancel-1")
