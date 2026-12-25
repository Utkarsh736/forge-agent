from __future__ import annotations

from pathlib import Path

import pytest

from forge_agent.config import (
    DEFAULT_MAX_STEPS,
    DEFAULT_TIMEOUT,
    PROVIDER_PRESETS,
    ConfigError,
    ProviderConfig,
    default_sessions_dir,
    load_config,
    resolve_database_url,
    resolve_sessions_dir,
)

VALID_ENV = {
    "GROQ_API_KEY": "test-api-key",
    "GROQ_MODEL": "test-model",
}


def test_load_config_uses_groq_preset() -> None:
    config = load_config(environ=VALID_ENV)

    assert config.provider.name == "groq"
    assert config.provider.base_url == PROVIDER_PRESETS["groq"].base_url
    assert config.provider.api_key.get_secret_value() == "test-api-key"
    assert config.provider.model == "test-model"
    assert config.provider.timeout == DEFAULT_TIMEOUT


def test_secret_is_not_exposed_in_repr() -> None:
    config = load_config(environ=VALID_ENV)

    assert "test-api-key" not in repr(config)


def test_environment_timeout_is_parsed() -> None:
    config = load_config(environ={**VALID_ENV, "GROQ_TIMEOUT": "12.5"})

    assert config.provider.timeout == 12.5


def test_environment_provider_and_base_url_are_used() -> None:
    config = load_config(
        environ={
            **VALID_ENV,
            "FORGE_PROVIDER": "groq",
            "FORGE_BASE_URL": "https://example.test/v1/",
        }
    )

    assert config.provider.name == "groq"
    assert config.provider.base_url == "https://example.test/v1"


def test_cli_values_override_environment() -> None:
    config = load_config(
        environ={
            **VALID_ENV,
            "GROQ_TIMEOUT": "30",
            "FORGE_BASE_URL": "https://env.test/v1",
        },
        provider="groq",
        base_url="https://cli.test/v1",
        api_key="cli-api-key",
        model="cli-model",
        timeout=5,
    )

    assert config.provider.name == "groq"
    assert config.provider.base_url == "https://cli.test/v1"
    assert config.provider.api_key.get_secret_value() == "cli-api-key"
    assert config.provider.model == "cli-model"
    assert config.provider.timeout == 5


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ConfigError, match="Unknown provider 'unknown'"):
        load_config(environ={**VALID_ENV, "FORGE_PROVIDER": "unknown"})


def test_invalid_base_url_is_rejected() -> None:
    with pytest.raises(ConfigError, match="must start with http"):
        load_config(environ={**VALID_ENV, "FORGE_BASE_URL": "ftp://example.test"})


def test_missing_api_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match="GROQ_API_KEY is not set"):
        load_config(environ={"GROQ_MODEL": "test-model"})


def test_blank_api_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match="GROQ_API_KEY is not set"):
        load_config(environ={**VALID_ENV, "GROQ_API_KEY": "   "})


def test_blank_model_is_rejected() -> None:
    with pytest.raises(ConfigError, match="GROQ_MODEL is not set"):
        load_config(environ={**VALID_ENV, "GROQ_MODEL": "   "})


@pytest.mark.parametrize("timeout", ["not-a-number", "0", "-5", "inf"])
def test_invalid_timeout_is_rejected(timeout: str) -> None:
    with pytest.raises(ConfigError, match="GROQ_TIMEOUT must be"):
        load_config(environ={**VALID_ENV, "GROQ_TIMEOUT": timeout})


def test_database_url_resolution() -> None:
    assert load_config(environ=VALID_ENV).database_url is None
    assert (
        load_config(
            environ={**VALID_ENV, "DATABASE_URL": "postgresql://x"}
        ).database_url
        == "postgresql://x"
    )
    both = {
        **VALID_ENV,
        "DATABASE_URL": "postgresql://fallback",
        "FORGE_DATABASE_URL": "postgresql://forge",
    }
    assert load_config(environ=both).database_url == "postgresql://forge"
    assert (
        load_config(environ=both, database_url="postgresql://cli").database_url
        == "postgresql://cli"
    )
    assert resolve_database_url({}) is None
    # credentials never leak into the config repr
    assert "postgresql://forge" not in repr(load_config(environ=both))


def test_api_server_settings_defaults_and_overrides() -> None:
    config = load_config(environ=VALID_ENV)
    assert config.host == "127.0.0.1"
    assert config.port == 8000
    assert config.api_token is None

    env_config = load_config(
        environ={
            **VALID_ENV,
            "FORGE_HOST": "0.0.0.0",
            "FORGE_PORT": "9000",
            "FORGE_API_TOKEN": "env-token",
        }
    )
    assert env_config.host == "0.0.0.0"
    assert env_config.port == 9000
    assert env_config.api_token.get_secret_value() == "env-token"  # type: ignore[union-attr]
    assert "env-token" not in repr(env_config)

    cli_config = load_config(
        environ=VALID_ENV, host="localhost", port=7000, api_token="cli-token"
    )
    assert cli_config.host == "localhost"
    assert cli_config.port == 7000

    with pytest.raises(ConfigError, match="FORGE_PORT must be at least 1"):
        load_config(environ={**VALID_ENV, "FORGE_PORT": "0"})


def test_budget_defaults() -> None:
    config = load_config(environ=VALID_ENV)

    assert config.max_steps == DEFAULT_MAX_STEPS
    assert config.max_context_tokens is None
    assert config.reserve_tokens == 0
    assert config.sessions_dir == default_sessions_dir(VALID_ENV)


def test_max_retries_default_env_and_cli() -> None:
    assert load_config(environ=VALID_ENV).max_retries == 2
    assert load_config(environ={**VALID_ENV, "FORGE_MAX_RETRIES": "5"}).max_retries == 5
    assert load_config(environ=VALID_ENV, max_retries=0).max_retries == 0

    with pytest.raises(ConfigError, match="FORGE_MAX_RETRIES must be at least 0"):
        load_config(environ={**VALID_ENV, "FORGE_MAX_RETRIES": "-1"})


def test_budget_environment_values_are_parsed() -> None:
    config = load_config(
        environ={
            **VALID_ENV,
            "FORGE_MAX_STEPS": "3",
            "FORGE_MAX_CONTEXT_TOKENS": "8000",
            "FORGE_RESERVE_TOKENS": "500",
            "FORGE_SESSIONS_DIR": "/tmp/forge-sessions",
        }
    )

    assert config.max_steps == 3
    assert config.max_context_tokens == 8000
    assert config.reserve_tokens == 500
    assert str(config.sessions_dir) == "/tmp/forge-sessions"


def test_budget_cli_values_override_environment() -> None:
    config = load_config(
        environ={**VALID_ENV, "FORGE_MAX_STEPS": "3", "FORGE_SESSIONS_DIR": "/tmp/env"},
        max_steps=12,
        max_context_tokens="4000",
        sessions_dir="/tmp/cli",
    )

    assert config.max_steps == 12
    assert config.max_context_tokens == 4000
    assert str(config.sessions_dir) == "/tmp/cli"


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"FORGE_MAX_STEPS": "many"}, "FORGE_MAX_STEPS must be an integer"),
        ({"FORGE_MAX_STEPS": "-1"}, "FORGE_MAX_STEPS must be at least 0"),
        (
            {"FORGE_MAX_CONTEXT_TOKENS": "0"},
            "FORGE_MAX_CONTEXT_TOKENS must be at least 1",
        ),
        ({"FORGE_RESERVE_TOKENS": "1.5"}, "FORGE_RESERVE_TOKENS must be an integer"),
    ],
)
def test_invalid_budgets_are_rejected(env: dict[str, str], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        load_config(environ={**VALID_ENV, **env})


def test_reserve_must_be_below_context_budget() -> None:
    with pytest.raises(ConfigError, match="reserve_tokens must be less than"):
        load_config(
            environ={**VALID_ENV, "FORGE_MAX_CONTEXT_TOKENS": "100"},
            reserve_tokens=100,
        )


def test_sessions_dir_resolution_precedence(tmp_path: Path) -> None:
    env = {
        "FORGE_SESSIONS_DIR": str(tmp_path / "env"),
        "XDG_DATA_HOME": str(tmp_path / "xdg"),
    }

    assert resolve_sessions_dir(env) == tmp_path / "env"
    assert resolve_sessions_dir(env, tmp_path / "cli") == tmp_path / "cli"
    assert resolve_sessions_dir({"XDG_DATA_HOME": str(tmp_path / "xdg")}) == (
        tmp_path / "xdg" / "forge" / "sessions"
    )
    assert (
        resolve_sessions_dir({"FORGE_SESSIONS_DIR": "~/forge-anywhere"})
        .as_posix()
        .endswith("forge-anywhere")
    )


def test_generic_forge_env_names_work_without_vendor_names() -> None:
    config = load_config(
        environ={
            "FORGE_API_KEY": "generic-key",
            "FORGE_MODEL": "generic-model",
            "FORGE_TIMEOUT": "12",
        }
    )

    assert config.provider.api_key is not None
    assert config.provider.api_key.get_secret_value() == "generic-key"
    assert config.provider.model == "generic-model"
    assert config.provider.timeout == 12


def test_generic_env_beats_preset_specific_env() -> None:
    config = load_config(
        environ={
            **VALID_ENV,
            "FORGE_API_KEY": "generic-key",
            "FORGE_MODEL": "generic-model",
            "FORGE_TIMEOUT": "9",
        }
    )

    assert config.provider.api_key.get_secret_value() == "generic-key"  # type: ignore[union-attr]
    assert config.provider.model == "generic-model"
    assert config.provider.timeout == 9


def test_ollama_preset_needs_no_key_and_defaults_model() -> None:
    config = load_config(environ={}, provider="ollama")

    assert config.provider.name == "ollama"
    assert config.provider.base_url == "http://localhost:11434/v1"
    assert config.provider.api_key is None
    assert config.provider.model == "llama3.2"


def test_ollama_model_and_key_overrides() -> None:
    by_preset_env = load_config(
        environ={"OLLAMA_MODEL": "qwen2.5", "OLLAMA_API_KEY": "local-key"},
        provider="ollama",
    )
    by_generic_env = load_config(
        environ={"OLLAMA_MODEL": "qwen2.5", "FORGE_MODEL": "mistral"},
        provider="ollama",
    )

    assert by_preset_env.provider.model == "qwen2.5"
    assert by_preset_env.provider.api_key.get_secret_value() == "local-key"  # type: ignore[union-attr]
    assert by_generic_env.provider.model == "mistral"


def test_blank_api_key_becomes_none_on_provider_config() -> None:
    config = ProviderConfig(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key="   ",
        model="llama3.2",
    )

    assert config.api_key is None


def test_blank_timeout_falls_back_to_default() -> None:
    config = load_config(environ={**VALID_ENV, "GROQ_TIMEOUT": "   "})

    assert config.provider.timeout == DEFAULT_TIMEOUT
