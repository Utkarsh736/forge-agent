"""The agent runtime that owns dependencies and coordinates a turn."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path

from forge_agent.messages import Message
from forge_agent.observability import record_turn, span
from forge_agent.providers.base import Provider
from forge_agent.runtime.context import ContextBudget, Summarizer
from forge_agent.runtime.events import (
    AgentEvent,
    EventSink,
    EventType,
    InMemoryEventSink,
)
from forge_agent.runtime.loop import StopReason, TurnResult, run_model_loop
from forge_agent.runtime.prompts import build_system_prompt
from forge_agent.runtime.state import SessionState
from forge_agent.tools import Tool, ToolRegistry, ensure_registry

DEFAULT_MAX_STEPS = 8


class AgentRuntime:
    """Coordinate a provider, a system prompt, and conversation state.

    The runtime owns its dependencies but not the conversation. Callers pass a
    :class:`~forge_agent.runtime.state.SessionState` into :meth:`run_turn`, so
    history can be inspected, saved, or reset without recreating the runtime.
    """

    def __init__(
        self,
        provider: Provider,
        model: str,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        event_sink: EventSink | None = None,
        system_prompt: str | None = None,
        cwd: str | Path | None = None,
        platform_name: str | None = None,
        today: date | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: ToolRegistry | Iterable[Tool] | None = None,
        cancel_event: threading.Event | None = None,
        context_budget: ContextBudget | None = None,
        summarizer: Summarizer | None = None,
        clock: Callable[[], float] = time.monotonic,
        streaming: bool = False,
    ) -> None:
        if max_steps < 0:
            raise ValueError("max_steps must be zero or greater")

        self.provider = provider
        self.model = model
        self.max_steps = max_steps
        self.event_sink = event_sink or InMemoryEventSink()
        self.system_prompt = (
            system_prompt
            if system_prompt is not None
            else build_system_prompt(
                cwd=cwd,
                platform_name=platform_name,
                today=today,
            )
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = ensure_registry(tools)
        self.cancel_event = cancel_event
        self.context_budget = context_budget
        self.summarizer = summarizer
        self.clock = clock
        self.streaming = streaming

    def start_session(self) -> SessionState:
        """Create a session with the system prompt already in place."""
        state = SessionState()
        self.ensure_system_prompt(state)
        return state

    def reset(self, state: SessionState) -> None:
        """Clear a session and install a fresh system prompt."""
        state.clear()
        self.ensure_system_prompt(state)

    def ensure_system_prompt(self, state: SessionState) -> bool:
        """Insert the system prompt when the session does not have one.

        An existing leading system message is left untouched, which lets callers
        supply their own prompt without the runtime overwriting it.
        """
        if state.messages and state.messages[0].role == "system":
            return False

        state.messages.insert(0, Message(role="system", content=self.system_prompt))
        return True

    def run_turn(
        self,
        state: SessionState,
        user_text: str,
        *,
        cancel_event: threading.Event | None = None,
    ) -> TurnResult:
        """Append a user message and run the model loop for one turn.

        ``cancel_event`` overrides the runtime's event for this turn when
        given; setting it asks the loop and any running tool to stop.
        """
        text = user_text.strip()
        if not text:
            raise ValueError("user_text must not be blank")

        self.ensure_system_prompt(state)
        user_message = state.add_user(user_text)
        self.event_sink.emit(
            AgentEvent(type=EventType.TURN_STARTED, message=user_message)
        )

        with span("forge.turn", {"forge.model": self.model}) as turn_span:
            result = run_model_loop(
                self.provider,
                state,
                model=self.model,
                max_steps=self.max_steps,
                event_sink=self.event_sink,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                tools=self.tools,
                cancel_event=cancel_event
                if cancel_event is not None
                else self.cancel_event,
                context_budget=self.context_budget,
                summarizer=self.summarizer,
                clock=self.clock,
                streaming=self.streaming,
            )
            turn_span.set_attributes(
                {
                    "forge.stop_reason": result.stop_reason.value,
                    "forge.steps": result.steps,
                    "forge.duration_seconds": result.duration_seconds,
                    "forge.total_tokens": result.usage.total_tokens
                    if result.usage is not None
                    else -1,
                }
            )
        record_turn(
            stop_reason=result.stop_reason.value,
            steps=result.steps,
            duration_seconds=result.duration_seconds,
            total_tokens=result.usage.total_tokens if result.usage else None,
        )
        return result

    @property
    def events(self) -> tuple[AgentEvent, ...]:
        """Events captured by the default in-memory sink, if one is in use."""
        if isinstance(self.event_sink, InMemoryEventSink):
            return tuple(self.event_sink.events)
        return ()


__all__ = ["AgentRuntime", "DEFAULT_MAX_STEPS", "StopReason", "TurnResult"]
