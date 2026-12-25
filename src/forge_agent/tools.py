"""Tool interface, registry, and the tool-result lifecycle.

A tool is any object with a ``definition`` (:class:`ToolDefinition`) and an
``execute(arguments, context)`` method returning the text the model should
see. Model output is untrusted: the registry parses call arguments and
validates them against the tool's declared schema (required fields, types,
and the other constraints implemented by :func:`validate_tool_arguments`)
before dispatch, and turns every failure mode -- unknown tool,
invalid arguments, a tool raising -- into an error :class:`ToolResult`
rather than an exception escaping into the turn. Cancellation is the one
result that stops a turn instead of being fed back to the model.
"""

from __future__ import annotations

import json
import re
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
            validate_tool_arguments(tool.definition, arguments)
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


def validate_tool_arguments(
    definition: ToolDefinition, arguments: Mapping[str, Any]
) -> None:
    """Validate parsed arguments against a tool's declared schema.

    Implements the JSON-schema subset tool authors actually declare:
    ``type`` (including bool-aware integer/number checks), ``required``,
    ``properties``, ``additionalProperties``, ``items``, ``enum``, string
    length/``pattern``, numeric bounds, and array size. Unknown keywords
    are ignored. Raises :class:`ToolArgumentError` naming every problem
    found, so the model can correct its call in one round trip.
    """
    errors: list[str] = []
    _validate_value(arguments, definition.parameters, "", errors)
    if errors:
        raise ToolArgumentError(
            f"Invalid arguments for tool '{definition.name}': "
            + "; ".join(errors)
            + "."
        )


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "null":
        return value is None
    return True  # unknown type names impose no constraint


def _validate_value(value: Any, schema: Any, path: str, errors: list[str]) -> None:
    if not isinstance(schema, Mapping):
        return
    label = f"argument '{path}'" if path else "arguments"

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{label} must be one of {list(schema['enum'])}")

    expected = schema.get("type")
    if isinstance(expected, str):
        if not _matches_type(value, expected):
            errors.append(f"{label} must be of type {expected}")
            return
    elif (
        isinstance(expected, list)
        and expected
        and not any(
            _matches_type(value, item) for item in expected if isinstance(item, str)
        )
    ):
        errors.append(
            f"{label} must be of type {' or '.join(str(i) for i in expected)}"
        )
        return

    if isinstance(value, dict):
        _validate_object(value, schema, path, errors)
    elif isinstance(value, list):
        _validate_array(value, schema, path, errors)
    elif isinstance(value, str):
        _validate_string(value, schema, label, errors)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        _validate_number(value, schema, label, errors)


def _validate_object(
    value: dict[str, Any],
    schema: Mapping[str, Any],
    path: str,
    errors: list[str],
) -> None:
    prefix = f"argument '{path}'" if path else "arguments"
    for name in schema.get("required") or []:
        if name not in value:
            errors.append(
                f"missing required argument '{name}'"
                if not path
                else f"{prefix} is missing required field '{name}'"
            )

    properties = schema.get("properties") or {}
    if isinstance(properties, Mapping):
        for name, subschema in properties.items():
            if name in value:
                child = f"{path}.{name}" if path else name
                _validate_value(value[name], subschema, child, errors)

    additional = schema.get("additionalProperties", True)
    if additional is False:
        for name in value:
            if isinstance(properties, Mapping) and name not in properties:
                errors.append(
                    f"unknown argument '{name}'"
                    if not path
                    else f"{prefix} has unknown field '{name}'"
                )
    elif isinstance(additional, Mapping):
        for name, item in value.items():
            if isinstance(properties, Mapping) and name in properties:
                continue
            child = f"{path}.{name}" if path else name
            _validate_value(item, additional, child, errors)


def _validate_array(
    value: list[Any],
    schema: Mapping[str, Any],
    path: str,
    errors: list[str],
) -> None:
    label = f"argument '{path}'" if path else "arguments"
    min_items = schema.get("minItems")
    if isinstance(min_items, int) and len(value) < min_items:
        errors.append(f"{label} must contain at least {min_items} items")
    max_items = schema.get("maxItems")
    if isinstance(max_items, int) and len(value) > max_items:
        errors.append(f"{label} must contain at most {max_items} items")
    item_schema = schema.get("items")
    if isinstance(item_schema, Mapping):
        for index, item in enumerate(value):
            _validate_value(item, item_schema, f"{path}[{index}]", errors)


def _validate_string(
    value: str,
    schema: Mapping[str, Any],
    label: str,
    errors: list[str],
) -> None:
    min_length = schema.get("minLength")
    if isinstance(min_length, int) and len(value) < min_length:
        errors.append(f"{label} must be at least {min_length} characters long")
    max_length = schema.get("maxLength")
    if isinstance(max_length, int) and len(value) > max_length:
        errors.append(f"{label} must be at most {max_length} characters long")
    pattern = schema.get("pattern")
    if isinstance(pattern, str):
        try:
            matched = re.search(pattern, value) is not None
        except re.error:
            matched = True
        if not matched:
            errors.append(f"{label} must match pattern {pattern!r}")


def _validate_number(
    value: int | float,
    schema: Mapping[str, Any],
    label: str,
    errors: list[str],
) -> None:
    bounds = (
        ("minimum", lambda v, b: v < b, "at least"),
        ("maximum", lambda v, b: v > b, "at most"),
        ("exclusiveMinimum", lambda v, b: v <= b, "greater than"),
        ("exclusiveMaximum", lambda v, b: v >= b, "less than"),
    )
    for keyword, violates, wording in bounds:
        bound = schema.get(keyword)
        if (
            isinstance(bound, (int, float))
            and not isinstance(bound, bool)
            and violates(value, bound)
        ):
            errors.append(f"{label} must be {wording} {bound}")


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
    "validate_tool_arguments",
]
