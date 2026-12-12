from __future__ import annotations

from collections.abc import Callable

import pytest

from forge_agent.cli import main
from forge_agent.config import ProviderConfig
from forge_agent.messages import Message
from forge_agent.providers.base import ProviderError
from forge_agent.providers.fake import text_response

from .conftest import RecordingFakeProvider

VALID_ENV = {
    "GROQ_API_KEY": "test-api-key",
    "GROQ_MODEL": "test-model",
}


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
    assert captured.err == ""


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
        "forge: GROQ_API_KEY is not set. Add GROQ_API_KEY=... to .env or export it.\n"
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
        environ=VALID_ENV,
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
    fake_provider: RecordingFakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], RecordingFakeProvider],
) -> None:
    fake_provider.responses.extend([ProviderError("model unavailable")])
    inputs = iter(["first prompt", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    exit_code = main(
        ["chat"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert captured.err == "forge: model unavailable\n"
