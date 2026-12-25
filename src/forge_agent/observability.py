"""Structured logging and OpenTelemetry telemetry for Forge.

Operational telemetry (logs, traces, metrics) is ephemeral: it answers
"what is the system doing right now?" without becoming part of the
conversation. Durable audit data is different — the persisted session
record (messages, tool calls/results, per-turn usage and timestamps) is
the audit trail. This module never writes durable state.

Traces and metrics instruments are created lazily from the global
OpenTelemetry providers, so with no SDK configured everything is a no-op
and the runtime pays only an attribute-lookup cost.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from opentelemetry import metrics, trace

if TYPE_CHECKING:
    from forge_agent.runtime.events import AgentEvent

TRACER_NAME = "forge_agent"

_EXTRA_FIELDS = (
    "forge_event",
    "session_id",
    "step",
    "stop_reason",
    "tool_call_id",
    "tool_name",
    "tool_status",
    "error",
    "compacted_messages",
    "context_tokens_before",
    "context_tokens_after",
    "duration_seconds",
    "total_tokens",
)


class JsonLogFormatter(logging.Formatter):
    """Render log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in _EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info and record.exc_info[0] is not None:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: int | str = logging.INFO) -> logging.Logger:
    """Install the JSON formatter on the root logger (idempotent)."""
    root = logging.getLogger()
    for handler in root.handlers:
        if getattr(handler, "_forge_json", False):
            break
    else:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonLogFormatter())
        handler._forge_json = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level)
    return root


def get_logger(name: str = "forge") -> logging.Logger:
    return logging.getLogger(name)


class LoggingEventSink:
    """An event sink that forwards runtime events to structured logs."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or get_logger("forge.runtime")

    def emit(self, event: AgentEvent) -> None:
        fields: dict[str, Any] = {"forge_event": event.type.value}
        if event.step:
            fields["step"] = event.step
        if event.tool_call_id:
            fields["tool_call_id"] = event.tool_call_id
        if event.tool_name:
            fields["tool_name"] = event.tool_name
        if event.tool_status:
            fields["tool_status"] = event.tool_status
        if event.stop_reason:
            fields["stop_reason"] = event.stop_reason
        if event.compacted_messages:
            fields["compacted_messages"] = event.compacted_messages
        if event.context_tokens_before is not None:
            fields["context_tokens_before"] = event.context_tokens_before
        if event.context_tokens_after is not None:
            fields["context_tokens_after"] = event.context_tokens_after
        if event.error:
            fields["error"] = event.error

        level = logging.WARNING
        if not event.error and event.tool_status != "error":
            level = logging.INFO
        if event.type.value == "text_delta":
            return  # deltas are far too frequent to log
        self._logger.log(level, event.type.value, extra=fields)


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


@contextmanager
def span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[trace.Span]:
    with get_tracer().start_as_current_span(name) as current:
        if attributes:
            current.set_attributes(attributes)
        yield current


def _meter() -> metrics.Meter:
    return metrics.get_meter(TRACER_NAME)


_instruments: dict[str, Any] = {}


def _counter(name: str) -> Any:
    return _instruments.setdefault(name, _meter().create_counter(name))


def _histogram(name: str) -> Any:
    return _instruments.setdefault(name, _meter().create_histogram(name))


def record_turn(
    *,
    stop_reason: str,
    steps: int,
    duration_seconds: float,
    total_tokens: int | None,
) -> None:
    _counter("forge.turns").add(1, {"stop_reason": stop_reason})
    _histogram("forge.turn.duration_seconds").record(
        duration_seconds, {"stop_reason": stop_reason}
    )
    _counter("forge.turn.steps").add(steps, {"stop_reason": stop_reason})
    if total_tokens is not None:
        _counter("forge.tokens.total").add(total_tokens)


def record_provider_call(*, outcome: str, duration_seconds: float) -> None:
    _counter("forge.provider.requests").add(1, {"outcome": outcome})
    _histogram("forge.provider.duration_seconds").record(
        duration_seconds, {"outcome": outcome}
    )


def record_tool_call(*, tool_name: str, status: str) -> None:
    _counter("forge.tool.calls").add(1, {"tool_name": tool_name, "status": status})


__all__ = [
    "JsonLogFormatter",
    "LoggingEventSink",
    "configure_logging",
    "get_logger",
    "get_tracer",
    "record_provider_call",
    "record_tool_call",
    "record_turn",
    "span",
]
