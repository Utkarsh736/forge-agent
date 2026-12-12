"""The model-step loop and the reasons a turn can stop."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from forge_agent.messages import Message
from forge_agent.providers.base import (
    ModelRequest,
    ModelResponse,
    Provider,
    ProviderError,
)
from forge_agent.runtime.events import AgentEvent, EventSink, EventType
from forge_agent.runtime.state import SessionState

_FOLLOW_UP_FINISH_REASONS = frozenset({"tool_calls", "function_call"})


class StopReason(StrEnum):
    """Why an agent turn ended."""

    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    PROVIDER_ERROR = "provider_error"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class TurnResult:
    """Outcome of one user turn.

    ``response`` contains the final provider response when one was received.
    Convenience properties expose the assistant message and its text.
    """

    stop_reason: StopReason
    response: ModelResponse | None = None
    error: ProviderError | None = None
    steps: int = 0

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
) -> TurnResult:
    """Run model steps until the turn completes or a stop condition is met.

    Tool execution is not part of the runtime yet. A response that reports
    ``tool_calls`` still asks for another model step, which lets the loop and
    its step limit be exercised before the tool layer exists.
    """
    if max_steps < 0:
        raise ValueError("max_steps must be zero or greater")

    if max_steps == 0:
        return _finish(
            event_sink,
            stop_reason=StopReason.MAX_STEPS,
            steps=0,
        )

    last_response: ModelResponse | None = None

    for step in range(1, max_steps + 1):
        event_sink.emit(AgentEvent(type=EventType.MODEL_REQUEST, step=step))
        request = ModelRequest(
            model=model,
            messages=list(state.messages),
            temperature=temperature,
            max_tokens=max_tokens,
        )

        try:
            response = provider.generate(request)
        except ProviderError as exc:
            return _finish(
                event_sink,
                stop_reason=StopReason.PROVIDER_ERROR,
                steps=step,
                error=exc,
            )
        except KeyboardInterrupt:
            return _finish(
                event_sink,
                stop_reason=StopReason.CANCELLED,
                steps=step,
            )

        state.append(response.message)
        last_response = response
        event_sink.emit(
            AgentEvent(
                type=EventType.MODEL_RESPONSE,
                step=step,
                message=response.message,
            )
        )

        if not _requests_follow_up(response):
            return _finish(
                event_sink,
                stop_reason=StopReason.COMPLETED,
                steps=step,
                response=response,
            )

    return _finish(
        event_sink,
        stop_reason=StopReason.MAX_STEPS,
        steps=max_steps,
        response=last_response,
    )


def _requests_follow_up(response: ModelResponse) -> bool:
    return response.finish_reason in _FOLLOW_UP_FINISH_REASONS


def _finish(
    event_sink: EventSink,
    *,
    stop_reason: StopReason,
    steps: int,
    response: ModelResponse | None = None,
    error: ProviderError | None = None,
) -> TurnResult:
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
    )


__all__ = ["StopReason", "TurnResult", "run_model_loop"]
