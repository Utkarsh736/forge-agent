"""Tool interface, registry, and the tool-result lifecycle.

A tool is any object with a ``definition`` (:class:`ToolDefinition`) and an
``execute(arguments, context)`` method returning the text the model should
see. Model output is untrusted: the registry parses and checks call
arguments before dispatch and turns every failure mode -- unknown tool,
invalid arguments, a tool raising -- into an error :class:`ToolResult`
rather than an exception escaping into the turn. Cancellation is the one
result that stops a turn instead of being fed back to the model.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from forge_agent.messages import Message, ToolCall, ToolDefinition


class ToolError(RuntimeError):
    """Base class for failures a tool reports deliberately."""


class ToolArgumentError(ToolError):
    """The model's tool-call arguments were not a valid JSON object."""


class ToolCancelledError(ToolError):
    """A tool stopped because execution was cancelled."""


class ToolResultStatus(StrEnum):
    """How one tool call ended."""

    SUCCESS = "success"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Cooperative cancellation handed to tools during execution."""

    cancel_event: threading.Event | None = None

    @property
    def cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def check_cancelled(self) -> None:
        """Raise :class:`ToolCancelledError` when cancellation was requested."""
        if self.cancelled:
            raise ToolCancelledError("Tool execution cancelled.")


@dataclass(frozen=True, slots=True)
class ToolResult:
    """The outcome of one tool call, ready to record as a tool message."""

    tool_call_id: str
    tool_name: str
    status: ToolResultStatus
    content: str = ""
    error: str | None = None

    @classmethod
    def success(cls, call: ToolCall, content: str) -> ToolResult:
        return cls(
            tool_call_id=call.id,
            tool_name=call.name,
            status=ToolResultStatus.SUCCESS,
            content=content,
        )

    @classmethod
    def error_result(
        cls, call: ToolCall, error: str, *, content: str = ""
    ) -> ToolResult:
        return cls(
            tool_call_id=call.id,
            tool_name=call.name,
            status=ToolResultStatus.ERROR,
            content=content,
            error=error,
        )

    @classmethod
    def cancelled(
        cls, call: ToolCall, error: str = "Tool execution cancelled."
    ) -> ToolResult:
        return cls(
            tool_call_id=call.id,
            tool_name=call.name,
            status=ToolResultStatus.CANCELLED,
            error=error,
        )

    @property
    def ok(self) -> bool:
        return self.status is ToolResultStatus.SUCCESS

    @property
    def is_error(self) -> bool:
        return self.status is ToolResultStatus.ERROR

    @property
    def is_cancelled(self) -> bool:
        return self.status is ToolResultStatus.CANCELLED

    def to_message(self) -> Message:
        """Render this result as the tool message answering the tool call."""
        if self.status is ToolResultStatus.SUCCESS:
            text = self.content
        else:
            text = self.error or self.content or "Tool execution failed."
        return Message(
            role="tool",
            content=text,
            name=self.tool_name,
            tool_call_id=self.tool_call_id,
        )


@runtime_checkable
class Tool(Protocol):
    """A callable unit of work the model can request."""

    definition: ToolDefinition

    def execute(
        self, arguments: Mapping[str, Any], context: ToolContext | None = None
    ) -> str:
        """Run the tool and return model-visible output text."""
        ...


class FunctionTool:
    """Adapt a plain ``Mapping -> str`` callable into a :class:`Tool`."""

    def __init__(
        self,
        name: str,
        func: Callable[[Mapping[str, Any]], str],
        *,
        description: str = "",
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self._func = func
        self.definition = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters if parameters is not None else _empty_schema(),
        )

    def execute(
        self, arguments: Mapping[str, Any], context: ToolContext | None = None
    ) -> str:
        if context is not None:
            context.check_cancelled()
        return self._func(arguments)


def _empty_schema() -> dict[str, Any]:
    return {"type": "object", "properties": {}}


class ToolRegistry:
    """Named tools, dispatched one validated tool call at a time."""

    def __init__(self, tools: Iterable[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or ():
            self.register(tool)

    def register(self, tool: Tool) -> Tool:
        """Add a tool; returns it so registration can decorate a class."""
        definition = getattr(tool, "definition", None)
        execute = getattr(tool, "execute", None)
        if not isinstance(definition, ToolDefinition) or not callable(execute):
            raise TypeError("tool must provide a ToolDefinition and execute()")
        if definition.name in self._tools:
            raise ValueError(f"tool already registered: {definition.name}")
        self._tools[definition.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def definitions(self) -> tuple[ToolDefinition, ...]:
        """Tool definitions in registration order, for model requests."""
        return tuple(tool.definition for tool in self._tools.values())

    def execute(self, call: ToolCall, context: ToolContext | None = None) -> ToolResult:
        """Run one tool call and always return a result.

        Unknown tools, invalid arguments, and tool failures become error
        results the model can see and recover from. Cancellation (a raised
        :class:`ToolCancelledError`, ``KeyboardInterrupt``, or a set cancel
        event) becomes a cancelled result and the tool is not run.
        """
        ctx = context or ToolContext()

        if ctx.cancelled:
            return ToolResult.cancelled(call)

        tool = self.get(call.name)
        if tool is None:
            return ToolResult.error_result(call, f"Unknown tool '{call.name}'.")

        try:
            arguments = parse_tool_arguments(call)
        except ToolArgumentError as exc:
            return ToolResult.error_result(call, str(exc))

        try:
            output = tool.execute(arguments, context=ctx)
        except ToolCancelledError as exc:
            return ToolResult.cancelled(call, str(exc) or "Tool execution cancelled.")
        except KeyboardInterrupt:
            return ToolResult.cancelled(call)
        except ToolError as exc:
            return ToolResult.error_result(call, str(exc) or exc.__class__.__name__)
        except Exception as exc:  # tool bug: report it, do not crash the turn
            detail = str(exc)
            message = (
                f"Tool '{call.name}' failed: {detail}"
                if detail
                else f"Tool '{call.name}' failed with {exc.__class__.__name__}."
            )
            return ToolResult.error_result(call, message)

        return ToolResult.success(call, "" if output is None else str(output))

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())


def parse_tool_arguments(call: ToolCall) -> dict[str, Any]:
    """Parse raw tool-call arguments, requiring a JSON object.

    Raises :class:`ToolArgumentError` for invalid JSON or a non-object
    payload. The registry has already decided the tool exists, so messages
    name it to help the model correct its next call.
    """
    raw = call.arguments or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ToolArgumentError(
            f"Invalid arguments for tool '{call.name}': not valid JSON ({exc})."
        ) from exc
    if not isinstance(parsed, dict):
        raise ToolArgumentError(
            f"Invalid arguments for tool '{call.name}': expected a JSON object."
        )
    return parsed


def ensure_registry(tools: ToolRegistry | Iterable[Tool] | None) -> ToolRegistry:
    """Normalize registry/iterable/None tool arguments into a registry."""
    if tools is None:
        return ToolRegistry()
    if isinstance(tools, ToolRegistry):
        return tools
    return ToolRegistry(tools)


__all__ = [
    "FunctionTool",
    "Tool",
    "ToolArgumentError",
    "ToolCancelledError",
    "ToolContext",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "ToolResultStatus",
    "ensure_registry",
    "parse_tool_arguments",
]
