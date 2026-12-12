# Forge

[![CI](https://github.com/Utkarsh736/forge-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Utkarsh736/forge-agent/actions/workflows/ci.yml)

An open-source, modular, model-agnostic agent harness built with Python.

Forge aims to provide a terminal-based environment for interacting with LLMs,
executing tools, managing sessions, and performing multi-step tasks.

## Status

Pre-alpha. The current milestone is the project foundation: a validated
configuration layer, a testable CLI composition root, and the initial Groq
provider integration. Tools, sessions, and the agent execution loop are not
implemented yet.

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- A [Groq API key](https://console.groq.com/keys)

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

1. CLI flags (`--api-key`, `--model`, `--timeout`)
2. Exported environment variables
3. Values in `.env`
4. Built-in defaults (timeout only)

| Variable       | Required | Default | Description                          |
|----------------|----------|---------|--------------------------------------|
| `GROQ_API_KEY` | Yes      | —       | Groq API key                         |
| `GROQ_MODEL`   | Yes      | —       | Groq model identifier                |
| `GROQ_TIMEOUT` | No       | `60`    | Request timeout in seconds           |

Missing or blank credentials produce a clear error and a non-zero exit code.
`forge --help` lists all available flags.

## Commands

| Command                        | Purpose                                |
|--------------------------------|----------------------------------------|
| `uv run forge "prompt"`        | Send a prompt through the CLI          |
| `uv run python -m forge_agent` | Run the package as a module            |
| `uv run pytest`                | Run the test suite                     |
| `uv run ruff check .`          | Lint the codebase                      |
| `uv run ruff format .`         | Format the codebase                    |
| `uv run ruff format --check .` | Verify formatting without changes      |
| `uv build`                     | Build source and wheel distributions   |

Exit codes: `0` success, `1` provider or network failure, `2` configuration or
usage error.

## Project structure

```text
src/forge_agent/
├── __init__.py        # Package metadata
├── __main__.py        # python -m forge_agent entry point
├── cli.py             # Argument parsing, composition root, exit codes
├── config.py          # Pydantic configuration models and loading
└── providers/
    ├── __init__.py    # Shared provider protocol
    └── groq.py        # Groq chat-completions provider
tests/
├── conftest.py        # Shared fake provider fixture
├── test_cli.py
└── test_config.py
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
