from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from forge_agent.messages import Message, ToolCall
from forge_agent.providers.base import (
    ModelRequest,
    ModelResponse,
    ProviderError,
    ProviderRateLimitError,
    Usage,
)
from forge_agent.providers.fake import (
    FakeProvider,
    text_response,
    tool_call_response,
)
from forge_agent.runtime import (
    AgentRuntime,
    ContextBudget,
    EventType,
    InMemoryEventSink,
    SessionState,
    StopReason,
)
from forge_agent.tools import (
    FunctionTool,
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResultStatus,
)


def echo_tool(seen: list[Mapping[str, Any]] | None = None) -> FunctionTool:
    def run(arguments: Mapping[str, Any]) -> str:
        if seen is not None:
            seen.append(arguments)
        return str(arguments.get("text", ""))

    return FunctionTool("echo", run)


def make_runtime(
    provider: FakeProvider,
    *,
    max_steps: int = 8,
    event_sink: InMemoryEventSink | None = None,
    tools: ToolRegistry | Iterable[Tool] | None = None,
    cancel_event: threading.Event | None = None,
) -> AgentRuntime:
    return AgentRuntime(
        provider,
        "test-model",
        max_steps=max_steps,
        event_sink=event_sink,
        system_prompt="test system prompt",
        tools=tools,
        cancel_event=cancel_event,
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
            tool_call_response(
                [ToolCall(id="call-1", name="echo", arguments='{"text": "one"}')]
            ),
            tool_call_response(
                [ToolCall(id="call-2", name="echo", arguments='{"text": "two"}')]
            ),
        ]
    )
    runtime = make_runtime(provider, max_steps=2, tools=ToolRegistry([echo_tool()]))
    state = SessionState()

    result = runtime.run_turn(state, "keep going")

    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.steps == 2
    assert result.content == ""
    assert len(provider.requests) == 2
    # Each step's tool call is answered before stopping, so history never
    # ends on an unanswered tool call.
    assert [message.role for message in state.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert [r.content for r in result.tool_results] == ["one", "two"]


def test_tool_calls_finish_reason_without_calls_completes() -> None:
    provider = FakeProvider([text_response("done", finish_reason="tool_calls")])
    runtime = make_runtime(provider)
    state = SessionState()

    result = runtime.run_turn(state, "hello")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.content == "done"
    assert result.steps == 1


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


def test_tool_call_runs_tool_and_model_answers_with_result() -> None:
    seen: list[Mapping[str, Any]] = []
    provider = FakeProvider(
        [
            tool_call_response(
                [ToolCall(id="call-1", name="echo", arguments='{"text": "hi"}')]
            ),
            text_response("you said hi"),
        ]
    )
    sink = InMemoryEventSink()
    runtime = make_runtime(
        provider, event_sink=sink, tools=ToolRegistry([echo_tool(seen)])
    )
    state = SessionState()

    result = runtime.run_turn(state, "echo hi")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.content == "you said hi"
    assert result.steps == 2
    assert seen == [{"text": "hi"}]
    assert [r.status for r in result.tool_results] == [ToolResultStatus.SUCCESS]
    # The second request advertises the tool and shows the model the result.
    assert provider.requests[0].tools == (echo_tool().definition,)
    assert provider.requests[1].messages[-1] == Message(
        role="tool", content="hi", name="echo", tool_call_id="call-1"
    )
    assert [message.role for message in state.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [event.type for event in sink.events] == [
        EventType.TURN_STARTED,
        EventType.MODEL_REQUEST,
        EventType.MODEL_RESPONSE,
        EventType.TOOL_CALL_REQUESTED,
        EventType.TOOL_CALL_COMPLETED,
        EventType.MODEL_REQUEST,
        EventType.MODEL_RESPONSE,
        EventType.TURN_COMPLETED,
    ]
    tool_events = [e for e in sink.events if e.tool_name == "echo"]
    assert [(e.tool_call_id, e.tool_status) for e in tool_events] == [
        ("call-1", None),
        ("call-1", "success"),
    ]


def test_multiple_tool_calls_run_in_order() -> None:
    provider = FakeProvider(
        [
            tool_call_response(
                [
                    ToolCall(id="call-1", name="echo", arguments='{"text": "a"}'),
                    ToolCall(id="call-2", name="echo", arguments='{"text": "b"}'),
                ]
            ),
            text_response("done"),
        ]
    )
    runtime = make_runtime(provider, tools=ToolRegistry([echo_tool()]))
    state = SessionState()

    result = runtime.run_turn(state, "echo both")

    assert result.stop_reason is StopReason.COMPLETED
    assert [r.content for r in result.tool_results] == ["a", "b"]
    tool_messages = [m for m in state.messages if m.role == "tool"]
    assert [(m.tool_call_id, m.content) for m in tool_messages] == [
        ("call-1", "a"),
        ("call-2", "b"),
    ]


def test_unknown_tool_result_is_fed_back_to_the_model() -> None:
    provider = FakeProvider(
        [
            tool_call_response([ToolCall(id="call-1", name="missing", arguments="{}")]),
            text_response("sorry, no such tool"),
        ]
    )
    runtime = make_runtime(provider, tools=ToolRegistry([echo_tool()]))
    state = SessionState()

    result = runtime.run_turn(state, "use the missing tool")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.tool_results[0].is_error
    assert provider.requests[1].messages[-1].content == "Unknown tool 'missing'."


def test_tool_failure_is_fed_back_then_model_recovers() -> None:
    def failing(_args: Mapping[str, Any]) -> str:
        raise RuntimeError("disk gone")

    provider = FakeProvider(
        [
            tool_call_response([ToolCall(id="call-1", name="boom", arguments="{}")]),
            text_response("recovered"),
        ]
    )
    runtime = make_runtime(provider, tools=[FunctionTool("boom", failing)])
    state = SessionState()

    result = runtime.run_turn(state, "boom")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.content == "recovered"
    assert result.tool_results[0].error == "Tool 'boom' failed: disk gone"


def test_invalid_tool_arguments_do_not_run_the_tool() -> None:
    seen: list[Mapping[str, Any]] = []
    provider = FakeProvider(
        [
            tool_call_response(
                [ToolCall(id="call-1", name="echo", arguments="not json")]
            ),
            text_response("fixed"),
        ]
    )
    runtime = make_runtime(provider, tools=ToolRegistry([echo_tool(seen)]))

    result = runtime.run_turn(SessionState(), "echo")

    assert result.stop_reason is StopReason.COMPLETED
    assert seen == []
    assert result.tool_results[0].is_error


def test_provider_error_after_a_tool_step_keeps_tool_history() -> None:
    error = ProviderError("down")
    provider = FakeProvider(
        [
            tool_call_response(
                [ToolCall(id="call-1", name="echo", arguments='{"text": "hi"}')]
            ),
            error,
        ]
    )
    runtime = make_runtime(provider, tools=ToolRegistry([echo_tool()]))
    state = SessionState()

    result = runtime.run_turn(state, "echo hi")

    assert result.stop_reason is StopReason.PROVIDER_ERROR
    assert result.error is error
    assert [r.content for r in result.tool_results] == ["hi"]
    assert state.messages[-1].role == "tool"


def test_set_cancel_event_before_tool_call_skips_all_pending_calls() -> None:
    seen: list[Mapping[str, Any]] = []
    cancel_event = threading.Event()

    class CancellingProvider(FakeProvider):
        def generate(self, request: ModelRequest) -> ModelResponse:
            cancel_event.set()
            return super().generate(request)

    provider = CancellingProvider(
        [
            tool_call_response(
                [
                    ToolCall(id="call-1", name="echo", arguments='{"text": "a"}'),
                    ToolCall(id="call-2", name="echo", arguments='{"text": "b"}'),
                ]
            ),
            text_response("never reached"),
        ]
    )
    runtime = make_runtime(
        provider, tools=ToolRegistry([echo_tool(seen)]), cancel_event=cancel_event
    )
    state = SessionState()

    result = runtime.run_turn(state, "echo both")

    assert result.stop_reason is StopReason.CANCELLED
    assert seen == []
    assert [r.status for r in result.tool_results] == [
        ToolResultStatus.CANCELLED,
        ToolResultStatus.CANCELLED,
    ]
    assert len(provider.requests) == 1
    assert [m.role for m in state.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]


def test_tool_interrupt_cancels_turn_and_answers_remaining_calls() -> None:
    seen: list[Mapping[str, Any]] = []

    def interrupting(arguments: Mapping[str, Any]) -> str:
        seen.append(arguments)
        raise KeyboardInterrupt

    provider = FakeProvider(
        [
            tool_call_response(
                [
                    ToolCall(id="call-1", name="echo", arguments='{"text": "a"}'),
                    ToolCall(id="call-2", name="echo", arguments='{"text": "b"}'),
                ]
            ),
            text_response("never reached"),
        ]
    )
    runtime = make_runtime(
        provider, tools=ToolRegistry([FunctionTool("echo", interrupting)])
    )
    state = SessionState()

    result = runtime.run_turn(state, "echo both")

    assert result.stop_reason is StopReason.CANCELLED
    assert len(seen) == 1
    assert [r.is_cancelled for r in result.tool_results] == [True, True]
    assert len(provider.requests) == 1


def test_cancel_event_set_before_first_step_stops_without_a_request() -> None:
    cancel_event = threading.Event()
    cancel_event.set()
    provider = FakeProvider()
    runtime = make_runtime(provider, cancel_event=cancel_event)

    result = runtime.run_turn(SessionState(), "hello")

    assert result.stop_reason is StopReason.CANCELLED
    assert result.steps == 0
    assert provider.requests == []


def test_no_tools_registered_means_no_tools_offered_and_calls_error() -> None:
    provider = FakeProvider(
        [
            tool_call_response([ToolCall(id="call-1", name="echo", arguments="{}")]),
            text_response("no tools here"),
        ]
    )
    runtime = make_runtime(provider)

    result = runtime.run_turn(SessionState(), "echo")

    assert provider.requests[0].tools == ()
    assert result.tool_results[0].error == "Unknown tool 'echo'."
    assert result.content == "no tools here"


def test_context_budget_compacts_history_before_request_and_emits_event() -> None:
    provider = FakeProvider([text_response("done")])
    sink = InMemoryEventSink()
    runtime = AgentRuntime(
        provider,
        "test-model",
        event_sink=sink,
        system_prompt="test system prompt",
        context_budget=ContextBudget(max_tokens=200),
    )
    state = SessionState(
        messages=[
            Message(role="system", content="test system prompt"),
            *[
                Message(role="user", content=f"old message {i} " + "x" * 160)
                for i in range(6)
            ],
        ]
    )

    result = runtime.run_turn(state, "latest prompt " + "y" * 40)

    assert result.stop_reason is StopReason.COMPLETED
    sent = provider.requests[0].messages
    assert any("summary" in m.content.lower() for m in sent)
    assert sent[-1].content.startswith("latest prompt")
    compacted = [e for e in sink.events if e.type is EventType.CONTEXT_COMPACTED]
    assert len(compacted) == 1
    assert compacted[0].compacted_messages >= 1
    assert compacted[0].context_tokens_before is not None
    assert compacted[0].context_tokens_after is not None
    assert compacted[0].context_tokens_after < compacted[0].context_tokens_before  # type: ignore[operator]


def test_unexpected_provider_exception_becomes_provider_error_result() -> None:
    class ExplodingProvider:
        def generate(self, request: ModelRequest) -> ModelResponse:
            raise RuntimeError("kaboom")

    runtime = AgentRuntime(
        ExplodingProvider(), "test-model", system_prompt="test system prompt"
    )
    state = SessionState()

    result = runtime.run_turn(state, "hello")

    assert result.stop_reason is StopReason.PROVIDER_ERROR
    assert result.error is not None
    assert "kaboom" in str(result.error)
    assert state.messages[-1] == Message(role="user", content="hello")


def test_turn_tracks_usage_and_duration_across_steps() -> None:
    readings = iter([0.0, 1.0, 10.0, 13.5])
    provider = FakeProvider(
        [
            tool_call_response(
                [ToolCall(id="call-1", name="echo", arguments='{"text": "hi"}')],
                usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            text_response(
                "done",
                usage=Usage(prompt_tokens=20, completion_tokens=7, total_tokens=0),
            ),
        ]
    )
    runtime = AgentRuntime(
        provider,
        "test-model",
        system_prompt="test system prompt",
        tools=ToolRegistry([echo_tool()]),
        clock=lambda: next(readings),
    )

    result = runtime.run_turn(SessionState(), "echo hi")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.usage == Usage(
        prompt_tokens=30, completion_tokens=12, total_tokens=42
    )
    assert result.duration_seconds == 1.0 + 3.5


def test_streaming_turn_emits_deltas_and_assembles_response() -> None:
    provider = FakeProvider(
        [
            tool_call_response(
                [ToolCall(id="call-1", name="echo", arguments='{"text": "hi"}')]
            ),
            text_response("you said hi"),
        ]
    )
    sink = InMemoryEventSink()
    runtime = AgentRuntime(
        provider,
        "test-model",
        event_sink=sink,
        system_prompt="test system prompt",
        tools=ToolRegistry([echo_tool()]),
        streaming=True,
    )

    result = runtime.run_turn(SessionState(), "echo hi")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.content == "you said hi"
    assert [r.content for r in result.tool_results] == ["hi"]
    deltas = [e.text_delta for e in sink.events if e.type is EventType.TEXT_DELTA]
    assert deltas == ["you said hi"]


def test_streaming_falls_back_when_provider_cannot_stream() -> None:
    provider = FakeProvider([text_response("plain")])

    class Hybrid:
        def generate(self, request: ModelRequest) -> ModelResponse:
            return provider.generate(request)

        def stream(self, request: ModelRequest):  # type: ignore[no-untyped-def]
            raise NotImplementedError("no streaming here")
            yield  # pragma: no cover

    runtime = AgentRuntime(
        Hybrid(),  # type: ignore[arg-type]
        "test-model",
        system_prompt="test system prompt",
        streaming=True,
    )

    result = runtime.run_turn(SessionState(), "hello")

    assert result.stop_reason is StopReason.COMPLETED
    assert result.content == "plain"


def test_failed_turn_still_tracks_duration() -> None:
    readings = iter([5.0, 7.25])
    provider = FakeProvider([ProviderError("down")])
    runtime = AgentRuntime(
        provider,
        "test-model",
        system_prompt="test system prompt",
        clock=lambda: next(readings),
    )

    result = runtime.run_turn(SessionState(), "hello")

    assert result.stop_reason is StopReason.PROVIDER_ERROR
    assert result.duration_seconds == 2.25
    assert result.usage is None


def test_tool_context_is_visible_to_tools() -> None:
    contexts: list[ToolContext | None] = []

    class RecordingTool:
        definition = echo_tool().definition

        def execute(
            self, arguments: Mapping[str, Any], context: ToolContext | None = None
        ) -> str:
            contexts.append(context)
            return "ok"

    provider = FakeProvider(
        [
            tool_call_response([ToolCall(id="call-1", name="echo", arguments="{}")]),
            text_response("done"),
        ]
    )
    runtime = make_runtime(provider, tools=ToolRegistry([RecordingTool()]))

    runtime.run_turn(SessionState(), "echo")

    assert contexts == [ToolContext()]
