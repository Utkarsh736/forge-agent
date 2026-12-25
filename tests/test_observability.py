from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

import pytest
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from forge_agent.messages import ToolCall
from forge_agent.observability import JsonLogFormatter, LoggingEventSink
from forge_agent.providers.fake import FakeProvider, text_response, tool_call_response
from forge_agent.runtime import AgentRuntime, EventType, SessionState
from forge_agent.runtime.events import AgentEvent
from forge_agent.tools import FunctionTool, ToolRegistry

SPAN_EXPORTER = InMemorySpanExporter()
METRIC_READER = InMemoryMetricReader()


@pytest.fixture(scope="module", autouse=True)
def otel_providers() -> None:
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(SPAN_EXPORTER))
    trace.set_tracer_provider(tracer_provider)
    metrics.set_meter_provider(MeterProvider(metric_readers=[METRIC_READER]))


def test_json_formatter_emits_structured_fields() -> None:
    record = logging.LogRecord(
        name="forge.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="tool failed",
        args=(),
        exc_info=None,
    )
    record.session_id = "s-1"  # type: ignore[attr-defined]
    record.tool_name = "echo"  # type: ignore[attr-defined]
    record.error = "boom"  # type: ignore[attr-defined]

    payload = json.loads(JsonLogFormatter().format(record))

    assert payload["level"] == "WARNING"
    assert payload["logger"] == "forge.test"
    assert payload["message"] == "tool failed"
    assert payload["session_id"] == "s-1"
    assert payload["tool_name"] == "echo"
    assert payload["error"] == "boom"
    assert "timestamp" in payload


def test_logging_sink_forwards_events_with_fields(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sink = LoggingEventSink(logging.getLogger("forge.test-sink"))
    with caplog.at_level(logging.INFO, logger="forge.test-sink"):
        sink.emit(
            AgentEvent(
                type=EventType.TOOL_CALL_COMPLETED,
                tool_name="echo",
                tool_status="error",
                error="boom",
                step=2,
            )
        )
        sink.emit(AgentEvent(type=EventType.TEXT_DELTA, text_delta="ignored"))

    records = [r for r in caplog.records if r.name == "forge.test-sink"]
    assert len(records) == 1
    record = records[0]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == "tool_call_completed"
    assert record.forge_event == "tool_call_completed"  # type: ignore[attr-defined]
    assert record.tool_name == "echo"  # type: ignore[attr-defined]
    assert record.step == 2  # type: ignore[attr-defined]


def test_runtime_turn_emits_spans_and_metrics() -> None:
    def echo(arguments: Mapping[str, Any]) -> str:
        return str(arguments.get("text", ""))

    provider = FakeProvider(
        [
            tool_call_response(
                [ToolCall(id="call-1", name="echo", arguments='{"text": "hi"}')]
            ),
            text_response("done"),
        ]
    )
    runtime = AgentRuntime(
        provider,
        "test-model",
        system_prompt="test system prompt",
        tools=ToolRegistry([FunctionTool("echo", echo)]),
    )

    result = runtime.run_turn(SessionState(), "echo hi")

    assert result.stop_reason.value == "completed"
    spans = SPAN_EXPORTER.get_finished_spans()
    names = [span.name for span in spans]
    assert "forge.turn" in names
    assert "forge.provider.call" in names
    tool_spans = [span for span in spans if span.name == "forge.tool.echo"]
    assert tool_spans
    assert tool_spans[0].attributes is not None
    assert tool_spans[0].attributes["forge.tool.status"] == "success"
    turn_spans = [span for span in spans if span.name == "forge.turn"]
    assert turn_spans[0].attributes is not None
    assert turn_spans[0].attributes["forge.stop_reason"] == "completed"

    metric_data = METRIC_READER.get_metrics_data()
    assert metric_data is not None
    collected: dict[str, float] = {}
    for resource_metrics in metric_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                total = 0.0
                for point in metric.data.data_points:
                    value = getattr(point, "value", None)
                    if isinstance(value, (int, float)):
                        total += float(value)
                    elif hasattr(point, "sum"):
                        total += float(point.sum)  # type: ignore[attr-defined]
                collected[metric.name] = collected.get(metric.name, 0.0) + total
    assert collected.get("forge.turns", 0) >= 1
    assert collected.get("forge.provider.requests", 0) >= 1
    assert collected.get("forge.tool.calls", 0) >= 1
