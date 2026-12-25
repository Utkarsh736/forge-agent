"""Application service behind the HTTP API.

The HTTP layer owns wire formats; this service owns session lifecycle and
turn execution. It depends on provider/runtime *interfaces* only: a
:class:`~forge_agent.providers.base.Provider`, a
:class:`~forge_agent.sessions.SessionRepository`, and tool/context
configuration — never on provider-specific types or transports.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable, Iterable
from datetime import UTC, datetime

from forge_agent.connectors import ConnectorRegistry, RepositoryConnector
from forge_agent.observability import LoggingEventSink, get_logger
from forge_agent.providers.base import Provider
from forge_agent.runtime import AgentRuntime, SessionState, StopReason, TurnResult
from forge_agent.runtime.context import ContextBudget, Summarizer
from forge_agent.runtime.events import EventSink
from forge_agent.sessions import (
    SessionNotFoundError,
    SessionRecord,
    SessionRepository,
    SessionSummary,
    TurnRecord,
    is_valid_session_id,
)
from forge_agent.tools import Tool, ToolRegistry, ensure_registry


class ApiError(Exception):
    """An error the HTTP layer can render with ``status_code``."""

    status_code = 500

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


class ApiValidationError(ApiError):
    status_code = 400


class ApiNotFoundError(ApiError):
    status_code = 404


class ApiConflictError(ApiError):
    status_code = 409


class AgentService:
    """Session lifecycle and turn execution over a repository + provider."""

    def __init__(
        self,
        provider: Provider,
        model: str,
        repository: SessionRepository,
        *,
        max_steps: int = 8,
        tools: ToolRegistry | Iterable[Tool] | None = None,
        context_budget: ContextBudget | None = None,
        summarizer: Summarizer | None = None,
        clock: Callable[[], datetime] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._repository = repository
        self._max_steps = max_steps
        self._tools = ensure_registry(tools)
        self._context_budget = context_budget
        self._summarizer = summarizer
        self._clock = clock or (lambda: datetime.now(UTC))
        self._log = logger or get_logger("forge.api")
        self.connectors = ConnectorRegistry()
        self.connectors.register(RepositoryConnector(repository))
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._active: dict[str, threading.Event] = {}

    @property
    def repository(self) -> SessionRepository:
        return self._repository

    def start(self) -> dict[str, str]:
        return self.connectors.start_all()

    def stop(self) -> dict[str, str]:
        return self.connectors.stop_all()

    # -- sessions ---------------------------------------------------------

    def create_session(
        self, session_id: str | None = None
    ) -> tuple[SessionRecord, bool]:
        """Create a session; returns ``(record, created)``.

        An explicit id that already exists returns the existing record
        with ``created=False`` so creation is safely repeatable.
        """
        sid = session_id or self._repository.new_id()
        if not is_valid_session_id(sid):
            raise ApiValidationError(f"invalid session id: {sid!r}")
        try:
            existing = self._repository.load(sid)
            return existing, False
        except SessionNotFoundError:
            pass
        record = self._repository.save(SessionRecord.new(sid, now=self._clock()))
        self._log.info(
            "session_created",
            extra={"session_id": sid, "forge_event": "session_created"},
        )
        return record, True

    def list_sessions(self) -> tuple[SessionSummary, ...]:
        return self._repository.list()

    def get_session(self, session_id: str) -> SessionRecord:
        self._validate_id(session_id)
        try:
            return self._repository.load(session_id)
        except SessionNotFoundError as exc:
            raise ApiNotFoundError(str(exc)) from exc

    def delete_session(self, session_id: str) -> None:
        self._validate_id(session_id)
        with self._guard:
            active = session_id in self._active
        if active:
            raise ApiConflictError(f"session {session_id} has an active turn")
        try:
            self._repository.delete(session_id)
        except SessionNotFoundError as exc:
            raise ApiNotFoundError(str(exc)) from exc
        self._log.info(
            "session_deleted",
            extra={"session_id": session_id, "forge_event": "session_deleted"},
        )

    # -- turns ------------------------------------------------------------

    def cancel(self, session_id: str) -> bool:
        """Request cancellation of the active turn; True if one was active."""
        self.get_session(session_id)
        with self._guard:
            event = self._active.get(session_id)
        if event is None:
            return False
        event.set()
        self._log.info(
            "turn_cancel_requested",
            extra={"session_id": session_id, "forge_event": "turn_cancel_requested"},
        )
        return True

    def is_active(self, session_id: str) -> bool:
        with self._guard:
            return session_id in self._active

    def run_turn(
        self,
        session_id: str,
        content: str,
        *,
        event_sink: EventSink | None = None,
        streaming: bool = False,
    ) -> TurnResult:
        """Run one turn, persist its history and audit record, return it.

        The turn is persisted whatever its outcome (completed, provider
        error, cancelled, max steps), mirroring the chat loop's guarantee.
        """
        if not isinstance(content, str) or not content.strip():
            raise ApiValidationError("content must be a non-blank string")
        self._validate_id(session_id)
        lock = self._lock_for(session_id)
        if not lock.acquire(blocking=False):
            raise ApiConflictError(f"session {session_id} already has an active turn")
        cancel_event = threading.Event()
        with self._guard:
            self._active[session_id] = cancel_event
        try:
            record = self.get_session(session_id)
            state = SessionState(messages=list(record.messages))
            runtime = AgentRuntime(
                self._provider,
                self._model,
                max_steps=self._max_steps,
                event_sink=event_sink or LoggingEventSink(),
                tools=self._tools,
                context_budget=self._context_budget,
                summarizer=self._summarizer,
                cancel_event=cancel_event,
                streaming=streaming,
            )
            started = self._clock()
            try:
                result = runtime.run_turn(state, content)
            except KeyboardInterrupt:
                result = TurnResult(stop_reason=StopReason.CANCELLED)
            finished = self._clock()
            turn_record = _turn_record(result, started, finished)
            self._repository.save_messages(
                session_id,
                state.messages,
                turns=[*record.turns, turn_record],
            )
            self._log.info(
                "turn_completed",
                extra={
                    "session_id": session_id,
                    "forge_event": "turn_completed",
                    "stop_reason": result.stop_reason.value,
                    "duration_seconds": result.duration_seconds,
                    "total_tokens": result.usage.total_tokens if result.usage else None,
                },
            )
            return result
        finally:
            with self._guard:
                self._active.pop(session_id, None)
            lock.release()

    # -- helpers ----------------------------------------------------------

    def _validate_id(self, session_id: str) -> None:
        if not isinstance(session_id, str) or not is_valid_session_id(session_id):
            raise ApiValidationError(f"invalid session id: {session_id!r}")

    def _lock_for(self, session_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(session_id, threading.Lock())


def _turn_record(
    result: TurnResult, started: datetime, finished: datetime
) -> TurnRecord:
    return TurnRecord(
        turn_id=f"turn-{uuid.uuid4().hex}",
        started_at=started,
        finished_at=finished,
        stop_reason=result.stop_reason.value,
        steps=result.steps,
        prompt_tokens=result.usage.prompt_tokens if result.usage else None,
        completion_tokens=result.usage.completion_tokens if result.usage else None,
        total_tokens=result.usage.total_tokens if result.usage else None,
        duration_seconds=result.duration_seconds,
        tool_results=tuple(
            {
                "tool_call_id": item.tool_call_id,
                "tool_name": item.tool_name,
                "status": item.status.value,
                "content": item.content,
                "error": item.error,
            }
            for item in result.tool_results
        ),
    )


__all__ = [
    "AgentService",
    "ApiConflictError",
    "ApiError",
    "ApiNotFoundError",
    "ApiValidationError",
]
