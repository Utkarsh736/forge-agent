"""PostgreSQL-backed session storage.

Implements the same :class:`~forge_agent.sessions.SessionRepository`
contract as the JSON file store. Session content (messages, including tool
calls and results) and per-turn audit records are stored as JSONB in one
row per session; the schema is versioned and migrated idempotently on
open (see :meth:`PostgresSessionStore.migrate`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from typing import Any

from forge_agent.messages import Message
from forge_agent.sessions import (
    SessionNotFoundError,
    SessionRecord,
    SessionStoreError,
    SessionSummary,
    TurnRecord,
    is_valid_session_id,
    new_session_id,
)

SCHEMA_VERSION = 1
_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

_MIGRATIONS: dict[int, str] = {
    1: """
        CREATE TABLE IF NOT EXISTS {schema}.forge_sessions (
            id TEXT PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            messages JSONB NOT NULL,
            turns JSONB NOT NULL DEFAULT '[]'::jsonb,
            schema_version INTEGER NOT NULL DEFAULT 1
        )
        """
}


class PostgresSessionStore:
    """Store sessions in PostgreSQL (one row per session)."""

    def __init__(
        self,
        database_url: str,
        *,
        schema: str = "forge",
        connect_timeout: int = 5,
        clock: Callable[[], datetime] | None = None,
        ensure_schema: bool = True,
    ) -> None:
        if not _SCHEMA_RE.fullmatch(schema):
            raise SessionStoreError(f"invalid PostgreSQL schema name: {schema!r}")
        self._database_url = database_url
        self._schema = schema
        self._connect_timeout = connect_timeout
        self._clock = clock or (lambda: datetime.now(UTC))
        if ensure_schema:
            self.migrate()

    def _connect(self) -> Any:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - psycopg is a dependency
            raise SessionStoreError(
                "psycopg is required for PostgreSQL session storage"
            ) from exc
        return psycopg.connect(
            self._database_url, connect_timeout=self._connect_timeout
        )

    def _qualified(self, table: str) -> str:
        return f'"{self._schema}".{table}'

    def migrate(self) -> None:
        """Apply pending schema migrations in order, idempotently."""
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{self._schema}"')
                cur.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self._qualified("forge_schema_migrations")} (
                        version INTEGER PRIMARY KEY,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                for version in sorted(_MIGRATIONS):
                    cur.execute(
                        f"SELECT 1 FROM {self._qualified('forge_schema_migrations')} "
                        "WHERE version = %s",
                        (version,),
                    )
                    if cur.fetchone() is not None:
                        continue
                    cur.execute(_MIGRATIONS[version].format(schema=f'"{self._schema}"'))
                    cur.execute(
                        f"INSERT INTO {self._qualified('forge_schema_migrations')} "
                        "(version) VALUES (%s)",
                        (version,),
                    )
                conn.commit()
        except SessionStoreError:
            raise
        except Exception as exc:
            raise SessionStoreError(
                f"could not initialize session schema: {exc}"
            ) from exc

    def ping(self) -> None:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        except Exception as exc:
            raise SessionStoreError(
                f"PostgreSQL session store is unreachable: {exc}"
            ) from exc

    def new_id(self) -> str:
        return new_session_id(self._clock())

    def save(self, record: SessionRecord) -> SessionRecord:
        if not is_valid_session_id(record.id):
            raise SessionStoreError(f"invalid session id: {record.id!r}")
        saved = SessionRecord(
            id=record.id,
            messages=record.messages,
            created_at=record.created_at,
            updated_at=self._clock(),
            turns=record.turns,
        )
        from psycopg.types.json import Jsonb

        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO {self._qualified("forge_sessions")}
                        (id, created_at, updated_at, messages, turns, schema_version)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        updated_at = EXCLUDED.updated_at,
                        messages = EXCLUDED.messages,
                        turns = EXCLUDED.turns,
                        schema_version = EXCLUDED.schema_version
                    """,
                    (
                        saved.id,
                        saved.created_at,
                        saved.updated_at,
                        Jsonb([m.model_dump(mode="json") for m in saved.messages]),
                        Jsonb([t.to_dict() for t in saved.turns]),
                        SCHEMA_VERSION,
                    ),
                )
                conn.commit()
        except SessionStoreError:
            raise
        except Exception as exc:
            raise SessionStoreError(
                f"could not save session '{saved.id}': {exc}"
            ) from exc
        return saved

    def save_messages(
        self,
        session_id: str,
        messages: Iterable[Message],
        turns: Iterable[TurnRecord] | None = None,
    ) -> SessionRecord:
        try:
            existing = self.load(session_id)
            created_at = existing.created_at
            preserved_turns = existing.turns
        except SessionNotFoundError:
            created_at = self._clock()
            preserved_turns = ()
        return self.save(
            SessionRecord(
                id=session_id,
                messages=tuple(messages),
                created_at=created_at,
                updated_at=self._clock(),
                turns=tuple(turns) if turns is not None else preserved_turns,
            )
        )

    def load(self, session_id: str) -> SessionRecord:
        if not is_valid_session_id(session_id):
            raise SessionStoreError(f"invalid session id: {session_id!r}")
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    f"SELECT id, created_at, updated_at, messages, turns "
                    f"FROM {self._qualified('forge_sessions')} WHERE id = %s",
                    (session_id,),
                )
                row = cur.fetchone()
        except Exception as exc:
            raise SessionStoreError(
                f"could not load session '{session_id}': {exc}"
            ) from exc
        if row is None:
            raise SessionNotFoundError(f"no such session: {session_id}")
        record_id, created_at, updated_at, messages, turns = row
        return SessionRecord.from_dict(
            {
                "id": record_id,
                "created_at": created_at.isoformat(),
                "updated_at": updated_at.isoformat(),
                "messages": messages,
                "turns": turns,
            }
        )

    def list(self) -> tuple[SessionSummary, ...]:
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    f"SELECT id, created_at, updated_at, messages, turns "
                    f"FROM {self._qualified('forge_sessions')} "
                    "ORDER BY updated_at DESC, id DESC"
                )
                rows = cur.fetchall()
        except Exception as exc:
            raise SessionStoreError(f"could not list sessions: {exc}") from exc
        summaries: list[SessionSummary] = []
        for record_id, created_at, updated_at, messages, turns in rows:
            try:
                record = SessionRecord.from_dict(
                    {
                        "id": record_id,
                        "created_at": created_at.isoformat(),
                        "updated_at": updated_at.isoformat(),
                        "messages": messages,
                        "turns": turns,
                    }
                )
            except SessionStoreError:
                continue
            summaries.append(record.summary())
        return tuple(summaries)

    def latest(self) -> SessionSummary | None:
        summaries = self.list()
        return summaries[0] if summaries else None

    def delete(self, session_id: str) -> None:
        if not is_valid_session_id(session_id):
            raise SessionStoreError(f"invalid session id: {session_id!r}")
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self._qualified('forge_sessions')} WHERE id = %s",
                    (session_id,),
                )
                deleted = cur.rowcount
                conn.commit()
        except Exception as exc:
            raise SessionStoreError(
                f"could not delete session '{session_id}': {exc}"
            ) from exc
        if deleted == 0:
            raise SessionNotFoundError(f"no such session: {session_id}")


__all__ = ["SCHEMA_VERSION", "PostgresSessionStore"]
