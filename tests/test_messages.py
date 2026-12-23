from __future__ import annotations

import pytest
from pydantic import ValidationError

from forge_agent.messages import Message, ToolCall, ToolDefinition


def test_tool_call_accepts_object_arguments_and_normalizes_to_json() -> None:
    call = ToolCall(id="call-1", name="echo", arguments={"text": "hi"})

    assert call.arguments == '{"text": "hi"}'


def test_tool_call_defaults_to_empty_object_arguments() -> None:
    assert ToolCall(id="call-1", name="ping").arguments == "{}"
    assert ToolCall(id="call-1", name="ping", arguments=None).arguments == "{}"


def test_tool_definition_defaults_to_empty_object_schema() -> None:
    definition = ToolDefinition(name="ping")

    assert definition.description == ""
    assert definition.parameters == {"type": "object", "properties": {}}


def test_assistant_message_carries_tool_calls_without_content() -> None:
    message = Message(
        role="assistant",
        tool_calls=(ToolCall(id="call-1", name="echo", arguments="{}"),),
    )

    assert message.content == ""
    assert message.tool_calls[0].name == "echo"


def test_tool_message_requires_tool_call_id() -> None:
    with pytest.raises(ValidationError, match="tool messages require tool_call_id"):
        Message(role="tool", content="done")


def test_tool_call_id_is_rejected_off_tool_messages() -> None:
    with pytest.raises(ValidationError, match="only valid for tool messages"):
        Message(role="user", content="hi", tool_call_id="call-1")


def test_tool_calls_are_only_valid_on_assistant_messages() -> None:
    call = ToolCall(id="call-1", name="echo")

    with pytest.raises(ValidationError, match="only valid on assistant messages"):
        Message(role="user", content="hi", tool_calls=(call,))


def test_tool_messages_cannot_carry_tool_calls() -> None:
    call = ToolCall(id="call-1", name="echo")

    with pytest.raises(ValidationError, match="cannot carry tool_calls"):
        Message(role="tool", content="done", tool_call_id="call-1", tool_calls=(call,))
