from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from forge_agent.messages import Message, ToolCall
from forge_agent.sessions import (
    FileSessionStore,
    SessionNotFoundError,
    SessionRecord,
    SessionRepository,
    SessionStoreError,
    TurnRecord,
    is_valid_session_id,
    new_session_id,
)


class Clock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def clock() -> Clock:
    return Clock(datetime(2026, 12, 23, 10, 0, 0, tzinfo=UTC))


@pytest.fixture
def store(tmp_path: Path, clock: Clock) -> FileSessionStore:
    return FileSessionStore(tmp_path / "sessions", clock=clock)


def messages() -> list[Message]:
    return [
        Message(role="system", content="prompt"),
        Message(role="user", content="first prompt"),
        Message(
            role="assistant",
            tool_calls=(ToolCall(id="call-1", name="echo", arguments="{}"),),
        ),
        Message(role="tool", content="hi", name="echo", tool_call_id="call-1"),
    ]


def test_save_and_load_round_trip(store: FileSessionStore, clock: Clock) -> None:
    record = SessionRecord.new("s-1", messages(), now=clock.now)

    saved = store.save(record)
    loaded = store.load("s-1")

    assert loaded == saved
    assert loaded.messages == tuple(messages())
    assert loaded.created_at == datetime(2026, 12, 23, 10, 0, tzinfo=UTC)


def test_save_updates_timestamp_but_preserves_created(
    store: FileSessionStore, clock: Clock
) -> None:
    store.save(SessionRecord.new("s-1", messages(), now=clock.now))
    clock.advance(hours=2)

    record = store.save_messages("s-1", [Message(role="user", content="later")])
    loaded = store.load("s-1")

    assert record.created_at == datetime(2026, 12, 23, 10, 0, tzinfo=UTC)
    assert loaded.updated_at == datetime(2026, 12, 23, 12, 0, tzinfo=UTC)


def test_save_messages_creates_new_session(store: FileSessionStore) -> None:
    record = store.save_messages("fresh", [Message(role="user", content="hi")])

    assert record.created_at == record.updated_at
    assert store.load("fresh").messages == (Message(role="user", content="hi"),)


def test_list_is_newest_first_with_summaries(
    store: FileSessionStore, clock: Clock
) -> None:
    store.save_messages("older", [Message(role="user", content="old work")])
    clock.advance(hours=1)
    long_text = "word " * 40
    store.save_messages("newer", [Message(role="user", content=long_text)])

    summaries = store.list()

    assert [s.id for s in summaries] == ["newer", "older"]
    assert summaries[0].message_count == 1
    assert summaries[0].title.endswith("…")
    assert len(summaries[0].title) == 60
    assert summaries[1].title == "old work"
    assert store.latest() == summaries[0]


def test_empty_store_lists_nothing(store: FileSessionStore) -> None:
    assert store.list() == ()
    assert store.latest() is None


def test_delete_removes_session(store: FileSessionStore) -> None:
    store.save_messages("s-1", [Message(role="user", content="hi")])

    store.delete("s-1")

    with pytest.raises(SessionNotFoundError):
        store.load("s-1")
    with pytest.raises(SessionNotFoundError, match="no such session: s-1"):
        store.delete("s-1")


def test_missing_session_raises_not_found(store: FileSessionStore) -> None:
    with pytest.raises(SessionNotFoundError, match="no such session: nope"):
        store.load("nope")


@pytest.mark.parametrize(
    "bad_id", ["", "../escape", "a/b", "a\\b", ".hidden", "sp ace"]
)
def test_invalid_ids_are_rejected(store: FileSessionStore, bad_id: str) -> None:
    assert not is_valid_session_id(bad_id)

    with pytest.raises(SessionStoreError, match="invalid session id"):
        store.load(bad_id)


def test_corrupt_file_raises_on_load_but_is_skipped_in_list(
    store: FileSessionStore, tmp_path: Path
) -> None:
    store.save_messages("good", [Message(role="user", content="ok")])
    store.directory.mkdir(parents=True, exist_ok=True)
    (store.directory / "broken.json").write_text("{not json", encoding="utf-8")
    (store.directory / "junk.txt").write_text("ignore me", encoding="utf-8")

    assert [s.id for s in store.list()] == ["good"]
    with pytest.raises(SessionStoreError, match="could not read session 'broken'"):
        store.load("broken")


def test_mismatched_record_id_is_rejected(store: FileSessionStore) -> None:
    store.directory.mkdir(parents=True, exist_ok=True)
    record = SessionRecord.new("other", [Message(role="user", content="hi")])
    (store.directory / "mine.json").write_text(
        json.dumps(record.to_dict()), encoding="utf-8"
    )

    with pytest.raises(SessionStoreError, match="contains id 'other'"):
        store.load("mine")


def test_save_leaves_no_temporary_files(store: FileSessionStore) -> None:
    store.save_messages("s-1", [Message(role="user", content="hi")])

    assert [p.name for p in store.directory.iterdir()] == ["s-1.json"]


def sample_turn() -> TurnRecord:
    start = datetime(2026, 12, 23, 10, 0, tzinfo=UTC)
    return TurnRecord(
        turn_id="turn-1",
        started_at=start,
        finished_at=start + timedelta(seconds=2),
        stop_reason="completed",
        steps=2,
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        duration_seconds=1.5,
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


def test_turn_records_round_trip(store: FileSessionStore, clock: Clock) -> None:
    record = SessionRecord.new("s-1", messages(), turns=[sample_turn()], now=clock.now)

    store.save(record)
    loaded = store.load("s-1")

    assert loaded.turns == (sample_turn(),)


def test_legacy_record_without_turns_loads_empty(
    store: FileSessionStore, clock: Clock
) -> None:
    record = SessionRecord.new("s-1", messages(), now=clock.now)
    store.save(record)
    path = store.directory / "s-1.json"
    data = json.loads(path.read_text())
    del data["turns"]
    path.write_text(json.dumps(data))

    assert store.load("s-1").turns == ()


def test_save_messages_preserves_turns_by_default(
    store: FileSessionStore, clock: Clock
) -> None:
    store.save(
        SessionRecord.new("s-1", messages(), turns=[sample_turn()], now=clock.now)
    )

    record = store.save_messages("s-1", [Message(role="user", content="next")])

    assert record.turns == (sample_turn(),)
    replaced = store.save_messages("s-1", [], turns=[])
    assert replaced.turns == ()


def test_file_store_satisfies_repository_protocol(store: FileSessionStore) -> None:
    assert isinstance(store, SessionRepository)
    store.ping()
    assert store.directory.is_dir()


def test_new_session_id_is_valid_and_sortable() -> None:
    first = new_session_id(datetime(2026, 1, 1, tzinfo=UTC))
    second = new_session_id(datetime(2026, 1, 2, tzinfo=UTC))

    assert is_valid_session_id(first)
    assert first.startswith("20260101-")
    assert second.startswith("20260102-")
    assert first != second
