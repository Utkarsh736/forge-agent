# Forge

[![CI](https://github.com/Utkarsh736/forge-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Utkarsh736/forge-agent/actions/workflows/ci.yml)

An open-source, modular, model-agnostic agent harness built with Python.

Forge aims to provide a terminal-based environment for interacting with LLMs,
executing tools, managing sessions, and performing multi-step tasks.

## Status

Pre-alpha. Milestone 1 is complete: Forge now has a typed provider boundary,
normalized messages and responses, an OpenAI-compatible HTTPX adapter, a Groq
configuration preset, and an in-memory fake provider for tests. Tools, sessions,
and the agent execution loop are not implemented yet.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI-compatible provider API key (the default preset is
  [Groq](https://console.groq.com/keys))

## Quickstart

```bash
git clone git@github.com:Utkarsh736/forge-agent.git
cd forge-agent

uv sync
cp .env.example .env
# Edit .env and set GROQ_API_KEY and GROQ_MODEL

uv run forge "Hello, Forge"
```

`uv run python -m forge_agent "Hello, Forge"` is equivalent to the `forge`
command.

## Configuration

Configuration is loaded once at the CLI composition root. Values are resolved
in this order:

1. CLI flags (`--provider`, `--base-url`, `--api-key`, `--model`, `--timeout`)
2. Exported environment variables
3. Values in `.env`
4. Preset or built-in defaults

| Variable         | Required | Default | Description                              |
|------------------|----------|---------|------------------------------------------|
| `FORGE_PROVIDER` | No       | `groq`  | Provider preset name                     |
| `FORGE_BASE_URL` | No       | preset  | OpenAI-compatible API root               |
| `GROQ_API_KEY`   | Yes      | —       | API key for the `groq` preset            |
| `GROQ_MODEL`     | Yes      | —       | Model identifier for the `groq` preset   |
| `GROQ_TIMEOUT`   | No       | `60`    | Request timeout in seconds               |

`FORGE_BASE_URL` should be the API root without `/chat/completions`; Forge adds
the chat-completions path. Groq is a preset in `config.py`, not a special case
in the provider adapter: `OpenAICompatibleProvider` can talk to any
OpenAI-compatible endpoint.

Missing or blank credentials produce a clear error and a non-zero exit code.
`forge --help` lists all available flags.

## Commands

| Command                                | Purpose                              |
|----------------------------------------|--------------------------------------|
| `uv run forge "prompt"`                | Send a prompt through the CLI        |
| `uv run python -m forge_agent`         | Run the package as a module          |
| `uv run pytest`                        | Run the offline test suite           |
| `FORGE_LIVE_TESTS=1 uv run pytest -m live` | Run the opt-in live smoke test   |
| `uv run ruff check .`                  | Lint the codebase                    |
| `uv run ruff format .`                 | Format the codebase                  |
| `uv run ruff format --check .`         | Verify formatting without changes    |
| `uv build`                             | Build source and wheel distributions |

Exit codes: `0` success, `1` provider or network failure, `2` configuration or
usage error.

## Provider layer

Providers implement:

```python
def generate(request: ModelRequest) -> ModelResponse: ...
```

`ModelRequest` carries the model, normalized messages, temperature, and max
tokens. `ModelResponse` carries the assistant message, finish reason, token
usage, and optional raw provider metadata. Failures use a typed taxonomy
(`ProviderAuthError`, `ProviderRateLimitError`, `ProviderTimeoutError`,
`ProviderResponseError`, `ProviderConnectionError`) so a retry layer can be
added later without changing the contract.

Tests use `providers/fake.py` and `httpx.MockTransport`; they never require an
API key or network access. The live smoke test is opt-in.

## Project structure

```text
src/forge_agent/
├── __init__.py        # Package metadata
├── __main__.py        # python -m forge_agent entry point
├── cli.py             # Argument parsing, composition root, exit codes
├── config.py          # Pydantic config, presets, env loading
├── messages.py        # Normalized chat messages
└── providers/
    ├── __init__.py    # Shared provider exports
    ├── base.py        # Provider protocol, models, error taxonomy
    ├── fake.py        # Scripted fake provider
    └── openai_compat.py  # HTTPX adapter for OpenAI-compatible APIs
tests/
├── conftest.py
├── test_cli.py
├── test_config.py
├── test_fake_provider.py
├── test_live_provider.py
└── test_openai_compat.py
```

## Development

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

See [AGENTS.md](AGENTS.md) for conventions and architecture rules.

## License

MIT. See [LICENSE](LICENSE).
