# AGENTS.md

Instructions for AI agents and contributors working on Forge.

## Setup

```bash
uv sync
cp .env.example .env  # then set GROQ_API_KEY and GROQ_MODEL
```

Python 3.12+ is required. uv reads `.python-version` and installs the pinned
interpreter when needed. Never commit `.env` or any real credentials.

## Commands

| Task                  | Command                          |
|-----------------------|----------------------------------|
| Run the CLI           | `uv run forge "prompt"`          |
| Run as a module       | `uv run python -m forge_agent`   |
| Run tests             | `uv run pytest`                  |
| Lint                  | `uv run ruff check .`            |
| Auto-fix lint         | `uv run ruff check --fix .`      |
| Format                | `uv run ruff format .`           |
| Check formatting      | `uv run ruff format --check .`   |
| Build                 | `uv build`                       |

Before handing off a change, run:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## Conventions

- Use conventional commits: `feat(scope): ...`, `fix(scope): ...`,
  `refactor(scope): ...`, `test: ...`, `docs: ...`, `ci: ...`, `chore: ...`.
- Keep commits focused and make sure the repository is in a working state.
- Add or update tests for behavior changes. Tests must not make network calls.
- Use type hints on public functions and keep lines compatible with Ruff's
  88-character limit.
- Ruff targets Python 3.12; avoid syntax or standard-library APIs newer than
  that.
- Prefer the standard library unless a dependency clearly earns its place.

## Architecture rules

- `forge_agent.cli.main` is the composition root. It loads `.env` once, builds
  validated configuration, creates a provider, and calls it.
- `forge_agent.config` owns environment variable names, validation, defaults,
  and precedence. Do not scatter `os.getenv` calls through the codebase.
- Configuration precedence is: CLI override, environment, `.env`, default.
- Providers implement the `Provider` protocol in `forge_agent.providers`:
  `ask(prompt: str) -> str`.
- Keep the core provider-agnostic. Provider response formats are normalized at
  the provider boundary.
- Provider construction is injected into `main`; tests use the fake provider in
  `tests/conftest.py` instead of patching HTTP.
- Missing or blank credentials are configuration errors (exit code `2`).
  Provider and network failures are runtime errors (exit code `1`).
- Do not import provider implementations from `config.py`.
- Treat model output as untrusted once tools are introduced.

## Layout

```text
src/forge_agent/
├── __init__.py
├── __main__.py
├── cli.py
├── config.py
└── providers/
    ├── __init__.py
    └── groq.py
tests/
├── conftest.py
├── test_cli.py
└── test_config.py
```

## Definition of done

- `uv sync --locked` succeeds.
- `uv run ruff check .` and `uv run ruff format --check .` pass.
- `uv run pytest` passes.
- `uv build` succeeds.
- README and `.env.example` still describe actual behavior.
- No secrets or generated caches are tracked.
