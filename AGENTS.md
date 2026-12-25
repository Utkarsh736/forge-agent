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

| Task                  | Command                                    |
|-----------------------|--------------------------------------------|
| Run the CLI           | `uv run forge "prompt"`                    |
| Run as a module       | `uv run python -m forge_agent`             |
| Run tests             | `uv run pytest`                            |
| Run live smoke test   | `FORGE_LIVE_TESTS=1 uv run pytest -m live` |
| Lint                  | `uv run ruff check .`                      |
| Auto-fix lint         | `uv run ruff check --fix .`                |
| Format                | `uv run ruff format .`                     |
| Check formatting      | `uv run ruff format --check .`             |
| Build                 | `uv build`                                 |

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
- Add or update tests for behavior changes. Tests must not make network calls;
  the only exception is the opt-in `live` marker.
- Use type hints on public functions and keep lines compatible with Ruff's
  88-character limit.
- Ruff targets Python 3.12; avoid syntax or standard-library APIs newer than
  that.
- Prefer the standard library unless a dependency clearly earns its place.

## Architecture rules

- `forge_agent.cli.main` is the composition root. It loads `.env` once, builds
  validated configuration, creates a provider, runs one turn or the chat loop
  through `AgentRuntime`, and closes the provider.
- `forge_agent.config` owns environment variable names, presets, validation,
  defaults, and precedence. Do not scatter `os.getenv` calls through the
  codebase.
- Configuration precedence is: CLI override, environment, `.env`, preset or
  built-in default.
- `forge_agent.messages` owns the provider-neutral `Message` model.
- `forge_agent.runtime` owns conversation state, event emission, the
  environment-aware system prompt, and the model-step loop. `AgentRuntime` owns
  dependencies; callers own and pass a `SessionState`.
- Providers implement the protocol in `forge_agent.providers.base`:
  `generate(request: ModelRequest) -> ModelResponse`.
- `OpenAICompatibleProvider` owns HTTPX concerns and provider JSON shapes. The
  CLI must not import `httpx` or parse provider-specific response JSON.
- Groq is a configuration preset in `PROVIDER_PRESETS`, not a code-level
  assumption in the adapter. Add new OpenAI-compatible providers as presets.
- Provider failures use the typed error taxonomy. Preserve `status_code` and
  `retry_after`; do not implement retries until a retry layer is added.
- API keys are `SecretStr` values and must not be logged or included in reprs.
- Provider construction is injected into `main`; tests use
  `providers/fake.py` and `httpx.MockTransport`.
- Missing or blank credentials are configuration errors (exit code `2`).
  Provider and network failures are runtime errors (exit code `1`).
- Do not import provider implementations from `config.py`.
- Treat model output as untrusted once tools are introduced.
- `forge_agent.tools` owns the tool interface, registry, and result
  lifecycle. The registry validates tool-call arguments and turns tool
  failures into error results; the runtime loop records one tool result per
  call and defines when a turn ends (see `runtime/loop.py`).
- `forge_agent.sessions` owns persistent session storage. The CLI (the
  composition root) loads/saves sessions and persists every chat turn,
  including failed or interrupted ones; the runtime itself stays storage-free.
- `runtime/context.py` owns token estimates, context budgets, and
  compaction. The loop compacts before each model request and never splits
  a tool call from its result.
- Provider presets (including local ones like `ollama`) are configuration
  in `config.py`, never special cases in an adapter. Generic `FORGE_*`
  provider settings win over preset-specific legacy names.
- `providers/retry.py` owns bounded retries for transient failures,
  honoring `retry_after`; the CLI composition root wraps the provider in
  it. Streaming is an optional provider capability (`stream()` yielding
  chunks, assembled by `assemble_stream`); the loop falls back to
  `generate` when unsupported, and the CLI streams only in chat.
- `forge_agent.builtin_tools` owns the workspace-confined built-in tools.
  Paths must stay under the workspace root; editing and command tools are
  registered only when the CLI opts in (`--enable-edit`/`--enable-run`) —
  never enable them by default.
- Tool argument validation implements a documented JSON-schema subset
  (see README); unsupported keywords are ignored, so keep built-in tool
  schemas inside the subset.
- `forge_agent.api` is the application boundary: the HTTP layer owns wire
  formats (JSON/SSE, auth) only, while `AgentService` owns sessions/turns
  against `Provider` and `SessionRepository` interfaces. Provider-specific
  logic never enters the API layer.
- Session storage selection lives in config (`FORGE_DATABASE_URL` selects
  PostgreSQL; unset means the file store). Both backends implement
  `SessionRepository` and persist messages plus per-turn audit records.
- `forge_agent.connectors` defines the connector lifecycle (start/health/
  stop) for long-lived integrations; `forge_agent.observability` owns
  structured logs and OpenTelemetry traces/metrics. Operational telemetry
  is ephemeral — durable audit data belongs in the session repository.

## Layout

```text
src/forge_agent/
├── __init__.py
├── __main__.py
├── cli.py
├── config.py
├── messages.py
├── tools.py
├── builtin_tools.py
├── sessions.py
├── postgres_sessions.py
├── connectors.py
├── observability.py
├── api/
│   ├── __init__.py
│   ├── service.py
│   └── http_server.py
├── providers/
│   ├── __init__.py
│   ├── base.py
│   ├── fake.py
│   ├── retry.py
│   └── openai_compat.py
└── runtime/
    ├── __init__.py
    ├── agent.py
    ├── context.py
    ├── events.py
    ├── loop.py
    ├── prompts.py
    └── state.py
examples/
└── coding_task.py
tests/
├── conftest.py
├── test_api.py
├── test_builtin_tools.py
├── test_cli.py
├── test_config.py
├── test_connectors.py
├── test_e2e_coding.py
├── test_fake_provider.py
├── test_live_provider.py
├── test_live_tools.py
├── test_observability.py
├── test_postgres_sessions.py
├── test_context.py
├── test_messages.py
├── test_openai_compat.py
├── test_provider_conformance.py
├── test_retry.py
├── test_runtime.py
├── test_sessions.py
└── test_tools.py
```

## Definition of done

- `uv sync --locked` succeeds.
- `uv run ruff check .` and `uv run ruff format --check .` pass.
- `uv run pytest` passes offline.
- `FORGE_LIVE_TESTS=1 uv run pytest -m live` passes when credentials are
  available.
- `uv build` succeeds.
- README and `.env.example` still describe actual behavior.
- No secrets or generated caches are tracked.
