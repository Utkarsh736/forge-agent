"""PostgreSQL session store tests (opt-in integration).

Set ``FORGE_TEST_DATABASE_URL`` to a disposable database (Compose provides
one) to run them; otherwise they skip so CI stays offline-capable. Each
test uses a unique schema that is dropped afterwards.
"""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from forge_agent.messages import Message, ToolCall
from forge_agent.postgres_sessions import PostgresSessionStore
from forge_agent.sessions import (
    SessionNotFoundError,
    SessionRecord,
    SessionRepository,
    SessionStoreError,
    TurnRecord,
)

DATABASE_URL = os.getenv("FORGE_TEST_DATABASE_URL", "")

pytestmark = pytest.mark.skipif(
    not DATABASE_URL,
    reason="set FORGE_TEST_DATABASE_URL to run PostgreSQL integration tests",
)


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 25, 9, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(clock: Clock) -> PostgresSessionStore:
    schema = f"test_{uuid.uuid4().hex[:16]}"
    pg = PostgresSessionStore(DATABASE_URL, schema=schema, clock=clock)
    yield pg
    import psycopg

    with psycopg.connect(DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        conn.commit()


def sample_messages() -> list[Message]:
    return [
        Message(role="system", content="prompt"),
        Message(role="user", content="first prompt"),
        Message(
            role="assistant",
            tool_calls=(ToolCall(id="call-1", name="echo", arguments="{}"),),
        ),
        Message(role="tool", content="hi", name="echo", tool_call_id="call-1"),
    ]


def sample_turn() -> TurnRecord:
    start = datetime(2026, 12, 25, 9, 0, tzinfo=UTC)
    return TurnRecord(
        turn_id="turn-1",
        started_at=start,
        finished_at=start + timedelta(seconds=1),
        stop_reason="completed",
        steps=1,
        prompt_tokens=3,
        completion_tokens=2,
        total_tokens=5,
        duration_seconds=0.25,
        tool_results=(
            {
                "tool_call_id": "call-1",
                "tool_name": "echo",
                "status": "success",
                "content": "hi",
                "error": None,
            },
        ),
    )


def test_satisfies_repository_and_pings(store: PostgresSessionStore) -> None:
    assert isinstance(store, SessionRepository)
    store.ping()


def test_round_trip_messages_and_turns(
    store: PostgresSessionStore, clock: Clock
) -> None:
    record = SessionRecord.new(
        "s-1", sample_messages(), turns=[sample_turn()], now=clock.now
    )

    saved = store.save(record)
    loaded = store.load("s-1")

    assert loaded == saved
    assert loaded.turns == (sample_turn(),)


def test_save_preserves_created_at_across_updates(
    store: PostgresSessionStore, clock: Clock
) -> None:
    store.save_messages("s-1", sample_messages())
    created = store.load("s-1").created_at
    clock.advance(hours=1)

    updated = store.save_messages("s-1", [Message(role="user", content="again")])

    assert updated.created_at == created
    assert updated.updated_at > created


def test_list_latest_and_delete(store: PostgresSessionStore, clock: Clock) -> None:
    store.save_messages("older", [Message(role="user", content="old work")])
    clock.advance(hours=1)
    store.save_messages("newer", [Message(role="user", content="new work")])

    summaries = store.list()

    assert [s.id for s in summaries] == ["newer", "older"]
    assert summaries[0].title == "new work"
    assert store.latest() is not None and store.latest().id == "newer"  # type: ignore[union-attr]

    store.delete("newer")
    with pytest.raises(SessionNotFoundError):
        store.load("newer")
    with pytest.raises(SessionNotFoundError):
        store.delete("newer")


def test_invalid_id_and_missing(store: PostgresSessionStore) -> None:
    with pytest.raises(SessionStoreError, match="invalid session id"):
        store.load("../escape")
    with pytest.raises(SessionNotFoundError, match="no such session: nope"):
        store.load("nope")


def test_migration_is_idempotent(store: PostgresSessionStore, clock: Clock) -> None:
    store.save_messages("s-1", [Message(role="user", content="hi")])

    store.migrate()
    reopened = PostgresSessionStore(
        DATABASE_URL,
        schema=store._schema,
        clock=clock,  # type: ignore[attr-defined]
    )

    assert reopened.load("s-1").messages == (Message(role="user", content="hi"),)


def test_invalid_schema_name_rejected() -> None:
    with pytest.raises(SessionStoreError, match="invalid PostgreSQL schema"):
        PostgresSessionStore(DATABASE_URL, schema="bad;drop", ensure_schema=False)
