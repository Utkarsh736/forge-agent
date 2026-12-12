from __future__ import annotations

from collections.abc import Callable

import pytest

from forge_agent.cli import main
from forge_agent.config import ProviderConfig

from .conftest import FakeProvider

VALID_ENV = {
    "GROQ_API_KEY": "test-api-key",
    "GROQ_MODEL": "test-model",
}


def test_prompt_is_joined_and_sent_to_provider(
    capsys: pytest.CaptureFixture[str],
    fake_provider: FakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], FakeProvider],
) -> None:
    exit_code = main(
        ["Hello,", "Forge"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    assert fake_provider.prompts == ["Hello, Forge"]
    captured = capsys.readouterr()
    assert captured.out == "fake response\n"
    assert captured.err == ""


def test_provider_receives_validated_configuration(
    fake_provider: FakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], FakeProvider],
) -> None:
    main(["hello"], provider_factory=fake_provider_factory, environ=VALID_ENV)

    assert fake_provider.config is not None
    assert fake_provider.config.api_key.get_secret_value() == "test-api-key"
    assert fake_provider.config.model == "test-model"
    assert fake_provider.config.timeout == 60.0


def test_cli_flags_override_environment(
    fake_provider: FakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], FakeProvider],
) -> None:
    main(
        ["--api-key", "cli-key", "--model", "cli-model", "--timeout", "5", "hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert fake_provider.config is not None
    assert fake_provider.config.api_key.get_secret_value() == "cli-key"
    assert fake_provider.config.model == "cli-model"
    assert fake_provider.config.timeout == 5.0


def test_prompt_is_read_from_stdin_when_not_supplied(
    monkeypatch: pytest.MonkeyPatch,
    fake_provider: FakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], FakeProvider],
) -> None:
    monkeypatch.setattr("builtins.input", lambda _prompt: "from stdin")

    exit_code = main(
        [],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 0
    assert fake_provider.prompts == ["from stdin"]


def test_blank_prompt_exits_with_usage_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fake_provider_factory: Callable[[ProviderConfig], FakeProvider],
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
    fake_provider_factory: Callable[[ProviderConfig], FakeProvider],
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
    fake_provider: FakeProvider,
    fake_provider_factory: Callable[[ProviderConfig], FakeProvider],
) -> None:
    fake_provider.error = RuntimeError("model unavailable")

    exit_code = main(
        ["hello"],
        provider_factory=fake_provider_factory,
        environ=VALID_ENV,
    )

    assert exit_code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "forge: model unavailable\n"
