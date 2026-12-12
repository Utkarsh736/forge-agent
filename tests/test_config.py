from __future__ import annotations

import pytest

from forge_agent.config import DEFAULT_TIMEOUT, ConfigError, load_config

VALID_ENV = {
    "GROQ_API_KEY": "test-api-key",
    "GROQ_MODEL": "test-model",
}


def test_load_config_from_environment() -> None:
    config = load_config(environ=VALID_ENV)

    assert config.provider.api_key == "test-api-key"
    assert config.provider.model == "test-model"
    assert config.provider.timeout == DEFAULT_TIMEOUT


def test_environment_timeout_is_parsed() -> None:
    config = load_config(environ={**VALID_ENV, "GROQ_TIMEOUT": "12.5"})

    assert config.provider.timeout == 12.5


def test_cli_values_override_environment() -> None:
    config = load_config(
        environ={**VALID_ENV, "GROQ_TIMEOUT": "30"},
        api_key="cli-api-key",
        model="cli-model",
        timeout=5,
    )

    assert config.provider.api_key == "cli-api-key"
    assert config.provider.model == "cli-model"
    assert config.provider.timeout == 5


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
