from __future__ import annotations

import pytest

from forge_agent.config import (
    DEFAULT_TIMEOUT,
    PROVIDER_PRESETS,
    ConfigError,
    load_config,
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
    with pytest.raises(ConfigError, match="GROQ_API_KEY must not be blank"):
        load_config(environ={**VALID_ENV, "GROQ_API_KEY": "   "})


def test_blank_model_is_rejected() -> None:
    with pytest.raises(ConfigError, match="GROQ_MODEL must not be blank"):
        load_config(environ={**VALID_ENV, "GROQ_MODEL": "   "})


@pytest.mark.parametrize("timeout", ["not-a-number", "0", "-5", "inf"])
def test_invalid_timeout_is_rejected(timeout: str) -> None:
    with pytest.raises(ConfigError, match="GROQ_TIMEOUT must be"):
        load_config(environ={**VALID_ENV, "GROQ_TIMEOUT": timeout})


def test_blank_timeout_falls_back_to_default() -> None:
    config = load_config(environ={**VALID_ENV, "GROQ_TIMEOUT": "   "})

    assert config.provider.timeout == DEFAULT_TIMEOUT
