from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import Any

import pytest

from forge_agent.messages import ToolCall, ToolDefinition
from forge_agent.tools import (
    FunctionTool,
    ToolCancelledError,
    ToolContext,
    ToolError,
    ToolRegistry,
    ToolResultStatus,
    parse_tool_arguments,
)


def echo_tool() -> FunctionTool:
    return FunctionTool(
        "echo",
        lambda arguments: str(arguments.get("text", "")),
        description="Repeat text",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )


def call(
    name: str = "echo", arguments: str = '{"text": "hi"}', *, call_id: str = "call-1"
) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


def test_registry_registers_and_lists_definitions_in_order() -> None:
    registry = ToolRegistry([echo_tool(), FunctionTool("ping", lambda args: "pong")])

    assert registry.definitions() == (
        ToolDefinition(
            name="echo",
            description="Repeat text",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        ),
        ToolDefinition(name="ping"),
    )
    assert "echo" in registry
    assert len(registry) == 2
    assert registry.get("missing") is None


def test_register_rejects_duplicates_and_non_tools() -> None:
    registry = ToolRegistry([echo_tool()])

    with pytest.raises(ValueError, match="tool already registered: echo"):
        registry.register(echo_tool())

    with pytest.raises(TypeError, match="ToolDefinition and execute"):
        registry.register(object())  # type: ignore[arg-type]


def test_successful_execution_returns_success_result_and_message() -> None:
    registry = ToolRegistry([echo_tool()])

    result = registry.execute(call())

    assert result.status is ToolResultStatus.SUCCESS
    assert result.ok
    assert result.content == "hi"
    assert result.error is None
    message = result.to_message()
    assert (message.role, message.name, message.tool_call_id) == (
        "tool",
        "echo",
        "call-1",
    )
    assert message.content == "hi"


def test_unknown_tool_is_an_error_result_not_an_exception() -> None:
    registry = ToolRegistry([echo_tool()])

    result = registry.execute(call(name="missing"))

    assert result.is_error
    assert result.error == "Unknown tool 'missing'."
    assert result.to_message().content == "Unknown tool 'missing'."


@pytest.mark.parametrize(
    "arguments",
    ["not json", "[1, 2]", '"text"', "42", "null"],
)
def test_non_object_or_invalid_arguments_are_error_results(arguments: str) -> None:
    registry = ToolRegistry([echo_tool()])

    result = registry.execute(call(arguments=arguments))

    assert result.is_error
    assert result.error is not None
    assert "Invalid arguments for tool 'echo'" in result.error


def test_parse_tool_arguments_rejects_non_objects() -> None:
    with pytest.raises(Exception, match="expected a JSON object"):
        parse_tool_arguments(call(arguments="[1]"))


def test_tool_error_and_unexpected_exception_become_error_results() -> None:
    def raises_tool_error(_args: Mapping[str, Any]) -> str:
        raise ToolError("nope")

    def raises_runtime_error(_args: Mapping[str, Any]) -> str:
        raise RuntimeError("boom")

    registry = ToolRegistry(
        [
            FunctionTool("tool_error", raises_tool_error),
            FunctionTool("runtime_error", raises_runtime_error),
        ]
    )

    tool_result = registry.execute(call(name="tool_error", arguments="{}"))
    runtime_result = registry.execute(call(name="runtime_error", arguments="{}"))

    assert tool_result.is_error
    assert tool_result.error == "nope"
    assert runtime_result.is_error
    assert runtime_result.error == "Tool 'runtime_error' failed: boom"


def test_cancelled_event_skips_execution_and_returns_cancelled_result() -> None:
    seen: list[Mapping[str, Any]] = []

    def record(arguments: Mapping[str, Any]) -> str:
        seen.append(arguments)
        return "ran"

    registry = ToolRegistry([FunctionTool("echo", record)])
    context = ToolContext(cancel_event=threading.Event())
    context.cancel_event.set()

    result = registry.execute(call(), context=context)

    assert result.is_cancelled
    assert seen == []
    assert result.to_message().content == "Tool execution cancelled."


def test_tool_raising_cancelled_error_returns_cancelled_result() -> None:
    def cancelling(_args: Mapping[str, Any]) -> str:
        raise ToolCancelledError("stopped by user")

    registry = ToolRegistry([FunctionTool("echo", cancelling)])

    result = registry.execute(call())

    assert result.is_cancelled
    assert result.error == "stopped by user"


def test_keyboard_interrupt_during_tool_returns_cancelled_result() -> None:
    def interrupting(_args: Mapping[str, Any]) -> str:
        raise KeyboardInterrupt

    registry = ToolRegistry([FunctionTool("echo", interrupting)])

    result = registry.execute(call())

    assert result.is_cancelled


def test_tool_can_poll_context_for_cancellation() -> None:
    event = threading.Event()

    class PollingTool:
        definition = ToolDefinition(name="poll")

        def execute(
            self, arguments: Mapping[str, Any], context: ToolContext | None = None
        ) -> str:
            event.set()
            assert context is not None
            context.check_cancelled()
            return "unreachable"

    registry = ToolRegistry([PollingTool()])

    result = registry.execute(
        call(name="poll", arguments="{}"), context=ToolContext(cancel_event=event)
    )

    assert result.is_cancelled
