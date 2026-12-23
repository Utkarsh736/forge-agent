"""Persistent local sessions: one JSON file per session in a directory.

A stored session is the full normalized message history plus creation and
update timestamps, written atomically (temporary file, then rename) so an
interrupted save cannot leave a half-written session behind. Session ids
are validated before any path is built from them, so an id can never escape
the sessions directory.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, Self, runtime_checkable

from pydantic import ValidationError

from forge_agent.messages import Message

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_TITLE_LIMIT = 60


class SessionStoreError(RuntimeError):
    """A stored session could not be read, written, or addressed."""


class SessionNotFoundError(SessionStoreError):
    """No stored session exists for the requested identifier."""


def is_valid_session_id(session_id: str) -> bool:
    return bool(_SESSION_ID_RE.fullmatch(session_id))


def new_session_id(now: datetime | None = None) -> str:
    """Generate a sortable, unique session identifier."""
    moment = now or datetime.now(UTC)
    return f"{moment:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """One persisted conversation."""

    id: str
    messages: tuple[Message, ...]
    created_at: datetime
    updated_at: datetime

    @property
    def title(self) -> str:
        """First user message, flattened and truncated, for listings."""
        for message in self.messages:
            if message.role == "user" and message.content.strip():
                text = " ".join(message.content.split())
                if len(text) > _TITLE_LIMIT:
                    text = f"{text[: _TITLE_LIMIT - 1]}…"
                return text
        return "(no user messages)"

    def summary(self) -> SessionSummary:
        return SessionSummary(
            id=self.id,
            created_at=self.created_at,
            updated_at=self.updated_at,
            message_count=len(self.messages),
            title=self.title,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "messages": [message.model_dump() for message in self.messages],
        }

    @classmethod
    def from_dict(cls, data: object) -> SessionRecord:
        if not isinstance(data, dict):
            raise SessionStoreError("session file does not contain an object")
        try:
            session_id = data["id"]
            messages = tuple(
                Message.model_validate(item) for item in data.get("messages", [])
            )
            created_at = _parse_datetime(data["created_at"], "created_at")
            updated_at = _parse_datetime(data["updated_at"], "updated_at")
        except SessionStoreError:
            raise
        except (KeyError, TypeError, ValidationError, ValueError) as exc:
            raise SessionStoreError(f"invalid session record: {exc}") from exc
        if not isinstance(session_id, str) or not is_valid_session_id(session_id):
            raise SessionStoreError(f"invalid session id in record: {session_id!r}")
        return cls(
            id=session_id,
            messages=messages,
            created_at=created_at,
            updated_at=updated_at,
        )

    @classmethod
    def new(
        cls,
        session_id: str,
        messages: Iterable[Message] = (),
        *,
        now: datetime | None = None,
    ) -> Self:
        moment = now or datetime.now(UTC)
        return cls(
            id=session_id,
            messages=tuple(messages),
            created_at=moment,
            updated_at=moment,
        )


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Listing information for one stored session."""

    id: str
    created_at: datetime
    updated_at: datetime
    message_count: int
    title: str


@runtime_checkable
class SessionStore(Protocol):
    """Persistence for session records, keyed by session identifier."""

    def new_id(self) -> str: ...

    def save(self, record: SessionRecord) -> SessionRecord: ...

    def save_messages(
        self, session_id: str, messages: Iterable[Message]
    ) -> SessionRecord: ...

    def load(self, session_id: str) -> SessionRecord: ...

    def list(self) -> tuple[SessionSummary, ...]: ...

    def latest(self) -> SessionSummary | None: ...

    def delete(self, session_id: str) -> None: ...


class FileSessionStore:
    """Store sessions as ``<id>.json`` files under one directory."""

    def __init__(
        self,
        directory: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.directory = Path(directory)
        self._clock = clock or (lambda: datetime.now(UTC))

    def new_id(self) -> str:
        return new_session_id(self._clock())

    def save(self, record: SessionRecord) -> SessionRecord:
        self._path_for(record.id)
        record = SessionRecord(
            id=record.id,
            messages=record.messages,
            created_at=record.created_at,
            updated_at=self._clock(),
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path_for(record.id)
        tmp_path = path.with_suffix(f".json.tmp-{uuid.uuid4().hex}")
        try:
            tmp_path.write_text(
                json.dumps(record.to_dict(), indent=2) + "\n", encoding="utf-8"
            )
            os.replace(tmp_path, path)
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            raise SessionStoreError(
                f"could not save session '{record.id}': {exc}"
            ) from exc
        return record

    def save_messages(
        self, session_id: str, messages: Iterable[Message]
    ) -> SessionRecord:
        """Persist messages, preserving the original creation time."""
        try:
            existing = self.load(session_id)
            created_at = existing.created_at
        except SessionNotFoundError:
            created_at = self._clock()
        return self.save(
            SessionRecord(
                id=session_id,
                messages=tuple(messages),
                created_at=created_at,
                updated_at=self._clock(),
            )
        )

    def load(self, session_id: str) -> SessionRecord:
        path = self._path_for(session_id)
        if not path.is_file():
            raise SessionNotFoundError(f"no such session: {session_id}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SessionStoreError(
                f"could not read session '{session_id}': {exc}"
            ) from exc
        record = SessionRecord.from_dict(data)
        if record.id != session_id:
            raise SessionStoreError(
                f"session file for '{session_id}' contains id '{record.id}'"
            )
        return record

    def list(self) -> tuple[SessionSummary, ...]:
        """Summaries newest-first; unreadable files are skipped."""
        if not self.directory.is_dir():
            return ()
        summaries: list[SessionSummary] = []
        for path in self.directory.glob("*.json"):
            if not is_valid_session_id(path.stem):
                continue
            try:
                summaries.append(self.load(path.stem).summary())
            except SessionStoreError:
                continue
        summaries.sort(key=lambda s: (s.updated_at, s.id), reverse=True)
        return tuple(summaries)

    def latest(self) -> SessionSummary | None:
        summaries = self.list()
        return summaries[0] if summaries else None

    def delete(self, session_id: str) -> None:
        path = self._path_for(session_id)
        if not path.is_file():
            raise SessionNotFoundError(f"no such session: {session_id}")
        try:
            path.unlink()
        except OSError as exc:
            raise SessionStoreError(
                f"could not delete session '{session_id}': {exc}"
            ) from exc

    def _path_for(self, session_id: str) -> Path:
        if not is_valid_session_id(session_id):
            raise SessionStoreError(f"invalid session id: {session_id!r}")
        return self.directory / f"{session_id}.json"


def _parse_datetime(value: object, field: str) -> datetime:
    if not isinstance(value, str):
        raise SessionStoreError(f"session record field '{field}' is not a string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SessionStoreError(
            f"session record field '{field}' is not a datetime: {value!r}"
        ) from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


__all__ = [
    "FileSessionStore",
    "SessionNotFoundError",
    "SessionRecord",
    "SessionStore",
    "SessionStoreError",
    "SessionSummary",
    "is_valid_session_id",
    "new_session_id",
]
