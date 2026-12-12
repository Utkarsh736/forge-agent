from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from forge_agent.messages import Message
from forge_agent.providers.base import (
    ModelRequest,
    ModelResponse,
    ProviderError,
    ProviderRateLimitError,
)
from forge_agent.providers.fake import FakeProvider, text_response
from forge_agent.runtime import (
    AgentRuntime,
    EventType,
    InMemoryEventSink,
    SessionState,
    StopReason,
)


def make_runtime(
    provider: FakeProvider,
    *,
    max_steps: int = 8,
    event_sink: InMemoryEventSink | None = None,
) -> AgentRuntime:
    return AgentRuntime(
        provider,
        "test-model",
        max_steps=max_steps,
        event_sink=event_sink,
        system_prompt="test system prompt",
    )


def test_turn_preserves_history_across_turns() -> None:
    provider = FakeProvider(
        [text_response("first reply"), text_response("second reply")]
    )
    runtime = make_runtime(provider)
    state = SessionState()

    first = runtime.run_turn(state, "first prompt")
    second = runtime.run_turn(state, "second prompt")

    assert first.stop_reason is StopReason.COMPLETED
    assert second.stop_reason is StopReason.COMPLETED
    assert provider.requests[0].messages == [
        Message(role="system", content="test system prompt"),
        Message(role="user", content="first prompt"),
    ]
    assert provider.requests[1].messages == [
        Message(role="system", content="test system prompt"),
        Message(role="user", content="first prompt"),
        Message(role="assistant", content="first reply"),
        Message(role="user", content="second prompt"),
    ]
    assert state.messages == [
        Message(role="system", content="test system prompt"),
        Message(role="user", content="first prompt"),
        Message(role="assistant", content="first reply"),
        Message(role="user", content="second prompt"),
        Message(role="assistant", content="second reply"),
    ]


def test_system_prompt_is_injected_with_environment_context() -> None:
    runtime = AgentRuntime(
        FakeProvider(),
        "test-model",
        cwd=Path("/tmp/forge-workspace"),
        platform_name="Linux",
        today=date(2026, 12, 12),
    )
    state = SessionState()

    runtime.run_turn(state, "hello")

    system_message = state.messages[0]
    assert system_message.role == "system"
    assert "Working directory: /tmp/forge-workspace" in system_message.content
    assert "Platform: Linux" in system_message.content
    assert "Date: 2026-12-12" in system_message.content


def test_existing_system_prompt_is_not_overwritten() -> None:
    runtime = make_runtime(FakeProvider())
    state = SessionState(
        messages=[Message(role="system", content="caller supplied prompt")]
    )

    runtime.run_turn(state, "hello")

    assert state.messages[0] == Message(role="system", content="caller supplied prompt")


def test_provider_failure_returns_error_result_and_keeps_user_message() -> None:
    error = ProviderRateLimitError("slow down", status_code=429, retry_after=1)
    provider = FakeProvider([error])
    sink = InMemoryEventSink()
    runtime = make_runtime(provider, event_sink=sink)
    state = SessionState()

    result = runtime.run_turn(state, "hello")

    assert result.stop_reason is StopReason.PROVIDER_ERROR
    assert result.error is error
    assert result.content == ""
    assert state.messages == [
        Message(role="system", content="test system prompt"),
        Message(role="user", content="hello"),
    ]
    assert [event.type for event in sink.events] == [
        EventType.TURN_STARTED,
        EventType.MODEL_REQUEST,
        EventType.TURN_COMPLETED,
    ]
    assert sink.events[-1].stop_reason == "provider_error"


def test_max_steps_stops_the_loop_and_reports_the_last_response() -> None:
    provider = FakeProvider(
        [
            text_response("step one", finish_reason="tool_calls"),
            text_response("step two", finish_reason="tool_calls"),
        ]
    )
    runtime = make_runtime(provider, max_steps=2)
    state = SessionState()

    result = runtime.run_turn(state, "keep going")

    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.steps == 2
    assert result.content == "step two"
    assert len(provider.requests) == 2
    assert [message.role for message in state.messages] == [
        "system",
        "user",
        "assistant",
        "assistant",
    ]


def test_zero_max_steps_stops_before_calling_the_provider() -> None:
    provider = FakeProvider()
    runtime = make_runtime(provider, max_steps=0)
    state = SessionState()

    result = runtime.run_turn(state, "hello")

    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.steps == 0
    assert provider.requests == []


def test_cancelled_provider_call_returns_cancelled_result() -> None:
    class InterruptingProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            raise KeyboardInterrupt

    runtime = AgentRuntime(
        InterruptingProvider(),
        "test-model",
        system_prompt="test system prompt",
    )

    result = runtime.run_turn(SessionState(), "hello")

    assert result.stop_reason is StopReason.CANCELLED
    assert result.error is None


def test_events_are_captured_in_memory_by_default() -> None:
    runtime = make_runtime(FakeProvider([text_response("hello back")]))

    runtime.run_turn(SessionState(), "hello")

    assert [event.type for event in runtime.events] == [
        EventType.TURN_STARTED,
        EventType.MODEL_REQUEST,
        EventType.MODEL_RESPONSE,
        EventType.TURN_COMPLETED,
    ]
    assert runtime.events[-1].stop_reason == "completed"


def test_blank_user_text_is_rejected_without_changing_state() -> None:
    runtime = make_runtime(FakeProvider())
    state = SessionState()

    with pytest.raises(ValueError, match="user_text must not be blank"):
        runtime.run_turn(state, "   ")

    assert state.messages == []


def test_provider_error_is_not_raised() -> None:
    provider = FakeProvider([ProviderError("failure")])
    runtime = make_runtime(provider)

    result = runtime.run_turn(SessionState(), "hello")

    assert isinstance(result.error, ProviderError)
