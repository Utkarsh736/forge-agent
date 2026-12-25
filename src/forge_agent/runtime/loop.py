"""The model-step loop, tool execution, and the reasons a turn can stop.

A turn ends when exactly one of these holds:

- ``completed``: the provider returned an assistant response with no tool
  calls. Presence of tool calls, not the ``finish_reason`` string, decides
  this -- a stray ``tool_calls`` finish reason with no calls has nothing
  left to run and completes.
- ``max_steps``: the model-step budget ran out while tool calls were still
  pending. Results for the last step's calls are recorded first, so the
  history never ends on an unanswered tool call.
- ``provider_error``: the provider raised a :class:`ProviderError` (or an
  unexpected exception, wrapped into one so a misbehaving provider cannot
  crash the turn).
- ``cancelled``: execution was interrupted (``KeyboardInterrupt``), a tool
  reported cancellation, or the cancel event was set before a model step
  or tool call. Pending calls get cancelled tool results and no further
  model step runs.

Tool failures are not turn-ending: unknown tools, invalid arguments, and
tools that raise produce error tool results that are fed back to the model
on the next step, subject to the step budget.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum

from forge_agent.messages import Message, ToolCall
from forge_agent.observability import record_provider_call, record_tool_call, span
from forge_agent.providers.base import (
    ModelRequest,
    ModelResponse,
    Provider,
    ProviderError,
    ProviderResponseError,
    StreamChunk,
    StreamingProvider,
    Usage,
    assemble_stream,
)
from forge_agent.runtime.context import (
    ContextBudget,
    Summarizer,
    compact_messages,
)
from forge_agent.runtime.events import AgentEvent, EventSink, EventType
from forge_agent.runtime.state import SessionState
from forge_agent.tools import (
    Tool,
    ToolContext,
    ToolRegistry,
    ToolResult,
    ensure_registry,
)


class StopReason(StrEnum):
    """Why an agent turn ended."""

    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    PROVIDER_ERROR = "provider_error"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class TurnResult:
    """Outcome of one user turn.

    ``response`` contains the final provider response when one was received,
    and ``tool_results`` every tool result recorded during the turn, in the
    order the calls were made. ``usage`` aggregates provider-reported token
    usage across all model steps, and ``duration_seconds`` sums the time
    spent inside provider calls (including failed attempts).
    """

    stop_reason: StopReason
    response: ModelResponse | None = None
    error: ProviderError | None = None
    steps: int = 0
    tool_results: tuple[ToolResult, ...] = field(default_factory=tuple)
    usage: Usage | None = None
    duration_seconds: float = 0.0

    @property
    def message(self) -> Message | None:
        """The final assistant message, if the provider returned one."""
        return self.response.message if self.response is not None else None

    assistant_message = message

    @property
    def content(self) -> str:
        """The final assistant text, or an empty string."""
        message = self.message
        return message.content if message is not None else ""

    @property
    def ok(self) -> bool:
        """Whether the turn completed without a failure or step limit."""
        return self.stop_reason is StopReason.COMPLETED


def run_model_loop(
    provider: Provider,
    state: SessionState,
    *,
    model: str,
    max_steps: int,
    event_sink: EventSink,
    temperature: float | None = None,
    max_tokens: int | None = None,
    tools: ToolRegistry | Iterable[Tool] | None = None,
    cancel_event: threading.Event | None = None,
    context_budget: ContextBudget | None = None,
    summarizer: Summarizer | None = None,
    clock: Callable[[], float] = time.monotonic,
    streaming: bool = False,
) -> TurnResult:
    """Run model steps (and any tools they request) until the turn ends."""
    if max_steps < 0:
        raise ValueError("max_steps must be zero or greater")

    registry = ensure_registry(tools)
    context = ToolContext(cancel_event=cancel_event)

    if max_steps == 0:
        return _finish(event_sink, stop_reason=StopReason.MAX_STEPS, steps=0)

    last_response: ModelResponse | None = None
    all_results: list[ToolResult] = []
    total_usage: Usage | None = None
    duration_seconds = 0.0

    for step in range(1, max_steps + 1):
        if context.cancelled:
            return _finish(
                event_sink,
                stop_reason=StopReason.CANCELLED,
                steps=step - 1,
                response=last_response,
                tool_results=all_results,
                usage=total_usage,
                duration_seconds=duration_seconds,
            )

        _compact(state, context_budget, summarizer, event_sink, step)

        event_sink.emit(AgentEvent(type=EventType.MODEL_REQUEST, step=step))
        request = ModelRequest(
            model=model,
            messages=list(state.messages),
            temperature=temperature,
            max_tokens=max_tokens,
            tools=registry.definitions(),
        )

        started = clock()
        try:
            with span(
                "forge.provider.call", {"forge.step": step, "forge.model": model}
            ):
                response = _generate(provider, request, event_sink, step, streaming)
        except ProviderError as exc:
            elapsed = clock() - started
            duration_seconds += elapsed
            record_provider_call(outcome="error", duration_seconds=elapsed)
            return _finish(
                event_sink,
                stop_reason=StopReason.PROVIDER_ERROR,
                steps=step,
                error=exc,
                tool_results=all_results,
                usage=total_usage,
                duration_seconds=duration_seconds,
            )
        except KeyboardInterrupt:
            elapsed = clock() - started
            duration_seconds += elapsed
            record_provider_call(outcome="cancelled", duration_seconds=elapsed)
            return _finish(
                event_sink,
                stop_reason=StopReason.CANCELLED,
                steps=step,
                tool_results=all_results,
                usage=total_usage,
                duration_seconds=duration_seconds,
            )
        except Exception as exc:  # a misbehaving provider must not crash the turn
            elapsed = clock() - started
            duration_seconds += elapsed
            record_provider_call(outcome="error", duration_seconds=elapsed)
            return _finish(
                event_sink,
                stop_reason=StopReason.PROVIDER_ERROR,
                steps=step,
                error=ProviderResponseError(
                    f"Provider failed unexpectedly: {exc.__class__.__name__}: {exc}"
                ),
                tool_results=all_results,
                usage=total_usage,
                duration_seconds=duration_seconds,
            )
        elapsed = clock() - started
        duration_seconds += elapsed
        record_provider_call(outcome="success", duration_seconds=elapsed)
        total_usage = _merge_usage(total_usage, response.usage)

        state.append(response.message)
        last_response = response
        event_sink.emit(
            AgentEvent(
                type=EventType.MODEL_RESPONSE,
                step=step,
                message=response.message,
            )
        )

        calls = response.tool_calls
        if not calls:
            return _finish(
                event_sink,
                stop_reason=StopReason.COMPLETED,
                steps=step,
                response=response,
                tool_results=all_results,
                usage=total_usage,
                duration_seconds=duration_seconds,
            )

        results, cancelled = _execute_tool_calls(
            calls,
            registry=registry,
            context=context,
            event_sink=event_sink,
            state=state,
            step=step,
        )
        all_results.extend(results)

        if cancelled:
            return _finish(
                event_sink,
                stop_reason=StopReason.CANCELLED,
                steps=step,
                response=response,
                tool_results=all_results,
                usage=total_usage,
                duration_seconds=duration_seconds,
            )

        if step == max_steps:
            return _finish(
                event_sink,
                stop_reason=StopReason.MAX_STEPS,
                steps=step,
                response=response,
                tool_results=all_results,
                usage=total_usage,
                duration_seconds=duration_seconds,
            )

    return _finish(
        event_sink,
        stop_reason=StopReason.MAX_STEPS,
        steps=max_steps,
        response=last_response,
        tool_results=all_results,
        usage=total_usage,
        duration_seconds=duration_seconds,
    )


def _generate(
    provider: Provider,
    request: ModelRequest,
    event_sink: EventSink,
    step: int,
    streaming: bool,
) -> ModelResponse:
    if streaming and isinstance(provider, StreamingProvider):
        try:
            return _collect_stream(provider.stream(request), event_sink, step)
        except NotImplementedError:
            pass  # streaming-capable in shape, but this provider declines
    return provider.generate(request)


def _collect_stream(
    chunks: Iterator[StreamChunk],
    event_sink: EventSink,
    step: int,
) -> ModelResponse:
    collected: list[StreamChunk] = []
    for chunk in chunks:
        collected.append(chunk)
        if chunk.content:
            event_sink.emit(
                AgentEvent(
                    type=EventType.TEXT_DELTA,
                    step=step,
                    text_delta=chunk.content,
                )
            )
    return assemble_stream(collected)


def _compact(
    state: SessionState,
    budget: ContextBudget | None,
    summarizer: Summarizer | None,
    event_sink: EventSink,
    step: int,
) -> None:
    if budget is None or not budget.enabled:
        return
    outcome = compact_messages(state.messages, budget, summarizer=summarizer)
    if not outcome.summarized:
        return
    state.messages[:] = outcome.messages
    event_sink.emit(
        AgentEvent(
            type=EventType.CONTEXT_COMPACTED,
            step=step,
            compacted_messages=outcome.compacted_messages,
            context_tokens_before=outcome.tokens_before,
            context_tokens_after=outcome.tokens_after,
        )
    )


def _execute_tool_calls(
    calls: tuple[ToolCall, ...],
    *,
    registry: ToolRegistry,
    context: ToolContext,
    event_sink: EventSink,
    state: SessionState,
    step: int,
) -> tuple[list[ToolResult], bool]:
    """Run each call in order, recording one tool message per call.

    Once a call is cancelled, the remaining calls are answered with
    cancelled results without running their tools.
    """
    results: list[ToolResult] = []
    cancelled = False

    for call in calls:
        event_sink.emit(
            AgentEvent(
                type=EventType.TOOL_CALL_REQUESTED,
                step=step,
                tool_call_id=call.id,
                tool_name=call.name,
            )
        )

        with span(
            f"forge.tool.{call.name}",
            {"forge.tool_name": call.name, "forge.tool_call_id": call.id},
        ) as tool_span:
            if cancelled:
                result = ToolResult.cancelled(call)
            else:
                result = registry.execute(call, context=context)
            tool_span.set_attribute("forge.tool.status", result.status.value)
        record_tool_call(tool_name=call.name, status=result.status.value)

        state.append(result.to_message())
        results.append(result)
        if result.is_cancelled:
            cancelled = True

        event_sink.emit(
            AgentEvent(
                type=EventType.TOOL_CALL_COMPLETED,
                step=step,
                tool_call_id=call.id,
                tool_name=call.name,
                tool_status=result.status.value,
                error=result.error,
            )
        )

    return results, cancelled


def _merge_usage(current: Usage | None, new: Usage | None) -> Usage | None:
    if new is None:
        return current
    new_total = new.total_tokens or (new.prompt_tokens + new.completion_tokens)
    if current is None:
        return Usage(
            prompt_tokens=new.prompt_tokens,
            completion_tokens=new.completion_tokens,
            total_tokens=new_total,
        )
    return Usage(
        prompt_tokens=current.prompt_tokens + new.prompt_tokens,
        completion_tokens=current.completion_tokens + new.completion_tokens,
        total_tokens=current.total_tokens + new_total,
    )


def _finish(
    event_sink: EventSink,
    *,
    stop_reason: StopReason,
    steps: int,
    response: ModelResponse | None = None,
    error: ProviderError | None = None,
    tool_results: Iterable[ToolResult] = (),
    usage: Usage | None = None,
    duration_seconds: float = 0.0,
) -> TurnResult:
    results = tuple(tool_results)
    event_sink.emit(
        AgentEvent(
            type=EventType.TURN_COMPLETED,
            step=steps,
            message=response.message if response is not None else None,
            stop_reason=stop_reason.value,
            error=str(error) if error is not None else None,
        )
    )
    return TurnResult(
        stop_reason=stop_reason,
        response=response,
        error=error,
        steps=steps,
        tool_results=results,
        usage=usage,
        duration_seconds=duration_seconds,
    )


__all__ = ["StopReason", "TurnResult", "run_model_loop"]
