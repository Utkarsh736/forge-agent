"""Event types and sinks emitted by the agent runtime."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from forge_agent.messages import Message


class EventType(StrEnum):
    """Kinds of events produced while a turn is running."""

    TURN_STARTED = "turn_started"
    MODEL_REQUEST = "model_request"
    MODEL_RESPONSE = "model_response"
    TEXT_DELTA = "text_delta"
    TOOL_CALL_REQUESTED = "tool_call_requested"
    TOOL_CALL_COMPLETED = "tool_call_completed"
    CONTEXT_COMPACTED = "context_compacted"
    TURN_COMPLETED = "turn_completed"


EventKind = EventType


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """A single runtime event.

    Events are intentionally small and provider-neutral. Tool events can be
    added without changing the sink contract.
    """

    type: EventType
    step: int = 0
    message: Message | None = None
    stop_reason: str | None = None
    error: str | None = None
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_status: str | None = None
    compacted_messages: int = 0
    context_tokens_before: int | None = None
    context_tokens_after: int | None = None
    text_delta: str = ""

    @property
    def kind(self) -> EventType:
        """Alias for :attr:`type` for readers that prefer ``kind``."""
        return self.type


@runtime_checkable
class EventSink(Protocol):
    """Destination for events emitted during a turn."""

    def emit(self, event: AgentEvent) -> None:
        """Record or forward one event."""
        ...


class InMemoryEventSink:
    """Collect events in order for tests and in-process observers."""

    def __init__(self, events: Iterable[AgentEvent] | None = None) -> None:
        self.events: list[AgentEvent] = list(events or [])

    def emit(self, event: AgentEvent) -> None:
        self.events.append(event)

    def clear(self) -> None:
        self.events.clear()


MemoryEventSink = InMemoryEventSink


__all__ = [
    "AgentEvent",
    "EventKind",
    "EventSink",
    "EventType",
    "InMemoryEventSink",
    "MemoryEventSink",
]
