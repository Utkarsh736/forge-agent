from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import pytest

from forge_agent.cli import _ProgressEventSink, main
from forge_agent.config import ProviderConfig
from forge_agent.messages import Message, ToolCall
from forge_agent.providers.base import ProviderError, Usage
from forge_agent.providers.fake import text_response, tool_call_response
from forge_agent.runtime.events import AgentEvent, EventType
from forge_agent.sessions import FileSessionStore

from .conftest import RecordingFakeProvider

VALID_ENV = {
    "GROQ_API_KEY": "test-api-key",
    "GROQ_MODEL": "test-model",
}


def env_with_sessions(tmp_path: Path) -> dict[str, str]:
    return {**VALID_ENV, "FORGE_SESSIONS_DIR": str(tmp_path / "sessions")}


def test_prompt_is_joined_and_sent_to_provider(
    capsys: pytest.CaptureFixture[str],
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["Hello,", "Forge"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    assert len(fake_provider.requests) == 1
    request = fake_provider.requests[0]
    assert request.model == "test-model"
    assert request.messages[0].role == "system"
    assert request.messages[1:] == [Message(role="user", content="Hello, Forge")]
    captured = capsys.readouterr()
    assert captured.out == "fake response\n"
    # Usage/duration summary goes to stderr, keeping stdout reply-only.
    assert captured.err.startswith("forge: ")


def test_one_shot_reports_usage_on_stderr(
    capsys: pytest.CaptureFixture[str],
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    fake_provider.responses.append(
        text_response("measured", usage=Usage(total_tokens=42))
    )

    exit_code = main(
        ["hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.out == "measured\n"
    assert "42 tokens" in captured.err


def test_builtin_read_tools_are_offered_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    fake_provider.responses.extend(
        [
            tool_call_response(
                [ToolCall(id="call-1", name="list_files", arguments="{}")]
            ),
            text_response("found notes.txt"),
        ]
    )

    exit_code = main(
        ["what files are here?"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    tool_names = [tool.name for tool in fake_provider.requests[0].tools]
    assert tool_names == ["list_files", "read_file", "search_text"]


def test_edit_and_run_tools_require_opt_in_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    (tmp_path / "app.py").write_text("old line\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    fake_provider.responses.extend(
        [
            tool_call_response(
                [
                    ToolCall(
                        id="call-1",
                        name="edit_file",
                        arguments=(
                            '{"path": "app.py", "old_text": "old line",'
                            ' "new_text": "new line"}'
                        ),
                    )
                ]
            ),
            text_response("edited"),
        ]
    )

    exit_code = main(
        ["--enable-edit", "--enable-run", "fix the line"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    tool_names = [tool.name for tool in fake_provider.requests[0].tools]
    assert tool_names == [
        "list_files",
        "read_file",
        "search_text",
        "edit_file",
        "write_file",
        "run_command",
    ]
    assert (tmp_path / "app.py").read_text() == "new line\n"


def test_invalid_workspace_is_usage_error(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["--workspace", str(tmp_path / "missing"), "hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 2
    assert "workspace does not exist" in capsys.readouterr().err
    assert fake_provider.requests == []


def test_serve_wires_service_with_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    captured: dict[str, object] = {}

    def fake_run_server(service, host, port, *, api_token=None):  # type: ignore[no-untyped-def]
        captured["host"] = host
        captured["port"] = port
        captured["api_token"] = api_token
        record, created = service.create_session("serve-1")
        captured["session_id"] = record.id
        captured["created"] = created

    monkeypatch.setattr("forge_agent.cli.run_server", fake_run_server)

    exit_code = main(
        ["serve", "--host", "0.0.0.0", "--port", "9100"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 0
    assert captured == {
        "host": "0.0.0.0",
        "port": 9100,
        "api_token": None,
        "session_id": "serve-1",
        "created": True,
    }
    stored = FileSessionStore(tmp_path / "sessions").load("serve-1")
    assert stored.id == "serve-1"


def test_serve_with_prompt_is_usage_error(
    capsys: pytest.CaptureFixture[str],
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["serve", "hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 2
    assert "forge serve" in capsys.readouterr().err


def test_provider_receives_validated_configuration(
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    main(["hello"], provider_factory=fake_provider_factory, environ=VALID_ENV)

    assert fake_provider.config is not None
    assert fake_provider.config.name == "groq"
    assert fake_provider.config.api_key.get_secret_value() == "test-api-key"
    assert fake_provider.config.model == "test-model"
    assert fake_provider.config.timeout == 60.0


def test_cli_flags_override_environment(
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    main(
        [
            "--provider",
            "groq",
            "--base-url",
            "https://cli.test/v1",
            "--api-key",
            "cli-key",
            "--model",
            "cli-model",
            "--timeout",
            "5",
            "hello",
        ],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert fake_provider.config is not None
    assert fake_provider.config.name == "groq"
    assert fake_provider.config.base_url == "https://cli.test/v1"
    assert fake_provider.config.api_key.get_secret_value() == "cli-key"
    assert fake_provider.config.model == "cli-model"
    assert fake_provider.config.timeout == 5.0


def test_prompt_is_read_from_stdin_when_not_supplied(
    monkeypatch: pytest.MonkeyPatch,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt: "from stdin")

    exit_code = main(
        [],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    assert fake_provider.requests[0].messages[0].role == "system"
    assert fake_provider.requests[0].messages[1:] == [
        Message(role="user", content="from stdin")
    ]


def test_blank_prompt_exits_with_usage_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt: "   ")

    exit_code = main(
        [],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 2
    assert "forge: enter a prompt." in capsys.readouterr().err


def test_missing_credentials_exit_cleanly(
    capsys: pytest.CaptureFixture[str],
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["hello"],
        provider_factory=fake_provider_factory,
        environ={"GROQ_MODEL": "test-model"},
    )

    assert exit_code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "forge: GROQ_API_KEY is not set. Add FORGE_API_KEY=... or "
        "GROQ_API_KEY=... to .env or export it.\n"
    )


def test_provider_failure_exits_with_error(
    capsys: pytest.CaptureFixture[str],
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    fake_provider.responses.append(ProviderError("model unavailable"))

    exit_code = main(
        ["hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "forge: model unavailable\n"


def test_chat_preserves_history_across_turns_and_resets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    fake_provider.responses.extend(
        [text_response("first reply"), text_response("second reply")]
    )
    inputs = iter(["first prompt", "/reset", "second prompt", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    exit_code = main(
        ["chat"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 0
    assert len(fake_provider.requests) == 2

    first_turn = fake_provider.requests[0].messages
    assert first_turn[0].role == "system"
    assert first_turn[1:] == [Message(role="user", content="first prompt")]

    second_turn = fake_provider.requests[1].messages
    assert second_turn[0].role == "system"
    assert second_turn[1:] == [Message(role="user", content="second prompt")]

    captured = capsys.readouterr()
    assert "first reply\n" in captured.out
    assert "Conversation reset.\n" in captured.out
    assert "second reply\n" in captured.out


def test_chat_reports_provider_errors_without_exiting(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    fake_provider.responses.extend([ProviderError("model unavailable")])
    inputs = iter(["first prompt", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    exit_code = main(
        ["chat"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.err == "forge: model unavailable\n"


def test_list_sessions_needs_no_credentials(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    store = FileSessionStore(tmp_path / "sessions")
    store.save_messages(
        "work-1",
        [Message(role="system", content="p"), Message(role="user", content="fix auth")],
    )

    exit_code = main(
        ["--list-sessions"],
        provider_factory=fake_provider_factory,
        environ={"FORGE_SESSIONS_DIR": str(tmp_path / "sessions")},
    )

    assert exit_code == 0
    out = capsys.readouterr().out
    assert "work-1" in out
    assert "fix auth" in out
    assert fake_provider.requests == []


def test_list_sessions_empty(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["--list-sessions"],
        provider_factory=fake_provider_factory,
        environ={"FORGE_SESSIONS_DIR": str(tmp_path / "sessions")},
    )

    assert exit_code == 0
    assert capsys.readouterr().out == "No sessions found.\n"


def test_reset_session_deletes_it(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    store = FileSessionStore(tmp_path / "sessions")
    store.save_messages("work-1", [Message(role="user", content="hi")])
    environ = {"FORGE_SESSIONS_DIR": str(tmp_path / "sessions")}

    assert (
        main(
            ["--reset-session", "work-1"],
            provider_factory=fake_provider_factory,
            environ=environ,
        )
        == 0
    )
    assert "Session work-1 reset." in capsys.readouterr().out

    assert (
        main(
            ["--reset-session", "work-1"],
            provider_factory=fake_provider_factory,
            environ=environ,
        )
        == 2
    )
    assert "no such session: work-1" in capsys.readouterr().err


def test_chat_session_persists_and_resumes_by_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    fake_provider.responses.extend([text_response("one"), text_response("two")])
    environ = env_with_sessions(tmp_path)

    first_inputs = iter(["first prompt", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(first_inputs))
    assert (
        main(
            ["chat", "--session", "work-1"],
            provider_factory=fake_provider_factory,
            environ=environ,
        )
        == 0
    )

    second_inputs = iter(["second prompt", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(second_inputs))
    assert (
        main(
            ["chat", "--session", "work-1"],
            provider_factory=fake_provider_factory,
            environ=environ,
        )
        == 0
    )

    resumed = fake_provider.requests[1].messages
    assert resumed[1:] == [
        Message(role="user", content="first prompt"),
        Message(role="assistant", content="one"),
        Message(role="user", content="second prompt"),
    ]
    stored = FileSessionStore(tmp_path / "sessions").load("work-1")
    assert stored.messages[-1] == Message(role="assistant", content="two")


def test_continue_resumes_latest_session(
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    store = FileSessionStore(tmp_path / "sessions")
    store.save_messages("older", [Message(role="user", content="older prompt")])
    store.save_messages(
        "latest",
        [
            Message(role="system", content="prompt"),
            Message(role="user", content="latest prompt"),
            Message(role="assistant", content="latest reply"),
        ],
    )

    exit_code = main(
        ["--continue", "next prompt"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 0
    assert fake_provider.requests[0].messages[1:] == [
        Message(role="user", content="latest prompt"),
        Message(role="assistant", content="latest reply"),
        Message(role="user", content="next prompt"),
    ]


def test_one_shot_without_session_flag_is_ephemeral(
    tmp_path: Path,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["hello"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 0
    assert not (tmp_path / "sessions").exists()


def test_one_shot_session_persists_even_when_turn_fails(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    fake_provider.responses.append(ProviderError("model unavailable"))

    exit_code = main(
        ["--session", "job-1", "hello"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 1
    assert capsys.readouterr().err == "forge: model unavailable\n"
    stored = FileSessionStore(tmp_path / "sessions").load("job-1")
    assert Message(role="user", content="hello") in stored.messages


def test_session_and_continue_conflict_is_usage_error(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["--session", "a", "--continue", "hello"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 2
    assert "--session and --continue cannot be combined" in capsys.readouterr().err


def test_invalid_session_id_is_usage_error(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["--session", "../escape", "hello"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 2
    assert "invalid session id" in capsys.readouterr().err
    assert fake_provider.requests == []


def test_budget_flags_are_wired_into_runtime(
    capsys: pytest.CaptureFixture[str],
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    exit_code = main(
        ["--max-steps", "0", "hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 1
    assert fake_provider.requests == []
    assert "maximum number of steps" in capsys.readouterr().err

    exit_code = main(
        ["--max-context-tokens", "100", "--reserve-tokens", "100", "hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )
    assert exit_code == 2


def test_progress_sink_reports_tools_and_compaction() -> None:
    stream = io.StringIO()
    text_stream = io.StringIO()
    sink = _ProgressEventSink(stream, text_stream)

    sink.emit(AgentEvent(type=EventType.TEXT_DELTA, text_delta="par"))
    sink.emit(AgentEvent(type=EventType.TEXT_DELTA, text_delta="tial"))
    sink.emit(AgentEvent(type=EventType.MODEL_REQUEST, step=1))
    sink.emit(AgentEvent(type=EventType.TOOL_CALL_REQUESTED, tool_name="echo"))
    sink.emit(
        AgentEvent(
            type=EventType.TOOL_CALL_COMPLETED,
            tool_name="echo",
            tool_status="error",
            error="boom",
        )
    )
    sink.emit(AgentEvent(type=EventType.CONTEXT_COMPACTED, compacted_messages=12))

    assert text_stream.getvalue() == "partial"
    output = stream.getvalue()
    assert "Running echo…" in output
    assert "echo failed: boom" in output
    assert "summarized 12 earlier messages" in output
    assert "model" not in output.lower().split("running")[0]


def test_transient_provider_failure_is_retried_by_default(
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    from forge_agent.providers.base import ProviderTimeoutError

    fake_provider.responses.extend(
        [ProviderTimeoutError("slow"), text_response("recovered")]
    )

    exit_code = main(
        ["hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    assert len(fake_provider.requests) == 2


def test_max_retries_zero_disables_retries(
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    from forge_agent.providers.base import ProviderTimeoutError

    fake_provider.responses.extend(
        [ProviderTimeoutError("slow"), text_response("never reached")]
    )

    exit_code = main(
        ["--max-retries", "0", "hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 1
    assert len(fake_provider.requests) == 1


def test_chat_streams_text_and_reports_usage(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    from forge_agent.providers.base import Usage

    fake_provider.responses.append(
        text_response("streamed reply", usage=Usage(total_tokens=42))
    )
    inputs = iter(["hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    exit_code = main(
        ["chat"],
        provider_factory=fake_provider_factory,
        environ=env_with_sessions(tmp_path),
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "streamed reply\n" in captured.out
    assert "42 tokens" in captured.err
