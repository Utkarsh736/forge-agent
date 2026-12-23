"""Normalized chat messages shared by every provider."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MessageRole = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    """A model request to run one tool, in provider-neutral form.

    ``arguments`` is the raw JSON string reported by the provider (usually a
    JSON object). It stays unparsed here: parsing and validating it is the
    tool layer's job, so malformed model output becomes a tool error result
    instead of a provider-preserved crash. An object may be passed instead of
    a string and is serialized to JSON for convenience.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: str = "{}"

    @field_validator("arguments", mode="before")
    @classmethod
    def _coerce_arguments(cls, value: Any) -> Any:
        if value is None:
            return "{}"
        if isinstance(value, dict):
            return json.dumps(value)
        return value


class ToolDefinition(BaseModel):
    """The provider-neutral schema a model is offered for one tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class Message(BaseModel):
    """A single chat message in Forge's provider-neutral format.

    Assistant messages may carry ``tool_calls``; ``tool`` messages are the
    results answering them and must carry the matching ``tool_call_id``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: MessageRole
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()

    @model_validator(mode="after")
    def _check_tool_shape(self) -> Message:
        if self.role == "tool":
            if self.tool_calls:
                raise ValueError("tool messages cannot carry tool_calls")
            if not self.tool_call_id:
                raise ValueError("tool messages require tool_call_id")
        elif self.tool_call_id is not None:
            raise ValueError("tool_call_id is only valid for tool messages")

        if self.tool_calls and self.role != "assistant":
            raise ValueError("tool_calls are only valid on assistant messages")

        return self


__all__ = ["Message", "MessageRole", "ToolCall", "ToolDefinition"]
