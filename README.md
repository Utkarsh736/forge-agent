# Forge

[![CI](https://github.com/Utkarsh736/forge-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Utkarsh736/forge-agent/actions/workflows/ci.yml)

An open-source, modular, model-agnostic agent harness built with Python.

Forge aims to provide a terminal-based environment for interacting with LLMs,
executing tools, managing sessions, and performing multi-step tasks.

## Demo


https://github.com/user-attachments/assets/47ed7786-b6bd-4e44-bd02-c5cb084dd250



## Status

Pre-alpha. Forge has a typed provider boundary, normalized messages and
responses, an OpenAI-compatible HTTPX adapter, Groq and local (Ollama)
configuration presets, and an in-memory fake provider. The agent runtime keeps conversation history,
injects an environment-aware system prompt, emits events, and supports both
one-shot prompts and an interactive chat loop. It can also run model-requested
tools through a registry and feed the results back to the model, including a
built-in workspace tool set (file listing/reading/search by default; editing
and command execution behind explicit opt-in flags). Chat sessions persist locally and can be resumed,
listed, and reset across runs, and long histories are compacted against a
configurable token budget. A deployable HTTP backend (`forge serve`) wraps
the same runtime with session/turn/cancel/health endpoints, file or
PostgreSQL session storage, structured logs, and OpenTelemetry traces and
metrics — see [Deployment](#deployment). See [Local workflow](#local-workflow).

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- An OpenAI-compatible provider API key (the default preset is
  [Groq](https://console.groq.com/keys)), or a local Ollama server with no
  key at all

## Quickstart

```bash
git clone git@github.com:Utkarsh736/forge-agent.git
cd forge-agent

uv sync
cp .env.example .env
# Edit .env and set GROQ_API_KEY and GROQ_MODEL

uv run forge "Hello, Forge"
uv run forge chat
```

`uv run python -m forge_agent "Hello, Forge"` is equivalent to the `forge`
command. The chat loop accepts `/exit` (or `/quit`) to leave and `/reset` to
clear the current conversation.

## Configuration

Configuration is loaded once at the CLI composition root. Values are resolved
in this order:

1. CLI flags (`--provider`, `--base-url`, `--api-key`, `--model`, `--timeout`,
   `--max-retries`, `--max-steps`, `--max-context-tokens`, `--reserve-tokens`,
   `--sessions-dir`, `--database-url`, `--host`, `--port`, `--api-token`)
2. Exported environment variables
3. Values in `.env`
4. Preset or built-in defaults

| Variable         | Required | Default | Description                              |
|------------------|----------|---------|------------------------------------------|
| `FORGE_PROVIDER` | No       | `groq`  | Provider preset name (`groq`, `ollama`)  |
| `FORGE_BASE_URL` | No       | preset  | OpenAI-compatible API root               |
| `FORGE_API_KEY`  | preset   | —       | Provider-neutral API key                 |
| `FORGE_MODEL`    | preset   | —       | Provider-neutral model identifier        |
| `FORGE_TIMEOUT`  | No       | `60`    | Provider-neutral request timeout (seconds) |
| `FORGE_MAX_RETRIES` | No    | `2`     | Retries after a transient provider failure |
| `GROQ_API_KEY` / `GROQ_MODEL` / `GROQ_TIMEOUT` | preset | — | Legacy Groq-specific names, still honored |
| `OLLAMA_MODEL` / `OLLAMA_API_KEY` / `OLLAMA_TIMEOUT` | No | `llama3.2` model | Legacy/local preset-specific names, still honored |
| `FORGE_SESSIONS_DIR` | No | XDG default | Directory holding persistent sessions |
| `FORGE_MAX_STEPS` | No      | `8`     | Model steps allowed per turn             |
| `FORGE_MAX_CONTEXT_TOKENS` | No | unset (unlimited) | Estimated context budget |
| `FORGE_RESERVE_TOKENS` | No | `0`     | Tokens held back from the context budget for the reply |
| `FORGE_DATABASE_URL` (or `DATABASE_URL`) | No | unset | PostgreSQL URL for sessions; unset uses the local JSON file store |
| `FORGE_API_TOKEN` | No | unset (open) | Bearer token required by the API except health checks |
| `FORGE_HOST` / `FORGE_PORT` | No | `127.0.0.1` / `8000` | Bind address for `forge serve` |

`FORGE_BASE_URL` should be the API root without `/chat/completions`; Forge adds
the chat-completions path. Presets live in `config.py`, not in the provider
adapter: `OpenAICompatibleProvider` can talk to any OpenAI-compatible endpoint.
Provider settings are provider-neutral first — `FORGE_API_KEY`, `FORGE_MODEL`,
and `FORGE_TIMEOUT` win over preset-specific names such as `GROQ_API_KEY` or
`OLLAMA_MODEL`, which remain supported for compatibility. The `ollama` preset
points at a local server (`http://localhost:11434/v1`), requires no API key,
and defaults to the `llama3.2` model; run `ollama serve` and `ollama pull
llama3.2` (or set `FORGE_MODEL` to another pulled model), then use
`FORGE_PROVIDER=ollama uv run forge chat`.

Missing or blank credentials produce a clear error and a non-zero exit code.
`forge --help` lists all available flags.

## Commands

| Command                                | Purpose                              |
|----------------------------------------|--------------------------------------|
| `uv run forge "prompt"`                | Send one prompt through the CLI      |
| `uv run forge chat`                    | Start an interactive chat session    |
| `uv run python -m forge_agent`         | Run the package as a module          |
| `uv run pytest`                        | Run the offline test suite           |
| `FORGE_LIVE_TESTS=1 uv run pytest -m live` | Run the opt-in live smoke test   |
| `uv run ruff check .`                  | Lint the codebase                    |
| `uv run ruff format .`                 | Format the codebase                  |
| `uv run ruff format --check .`         | Verify formatting without changes    |
| `uv build`                             | Build source and wheel distributions |

Exit codes: `0` success, `1` provider or network failure, `2` configuration or
usage error. Interrupted turns exit `130`.

## Provider layer

Providers implement:

```python
def generate(request: ModelRequest) -> ModelResponse: ...
```

`ModelRequest` carries the model, normalized messages, temperature, max
tokens, and any tool definitions on offer. `ModelResponse` carries the
assistant message (including any tool calls it requested), finish reason,
token usage, and optional raw provider metadata. Failures use a typed taxonomy
(`ProviderAuthError`, `ProviderRateLimitError`, `ProviderTimeoutError`,
`ProviderResponseError`, `ProviderConnectionError`), preserving `status_code`
and `retry_after` for the retry layer.

The CLI wraps the provider in `RetryingProvider` (`providers/retry.py`):
transient failures (rate limit, timeout, connection, HTTP 408/409/425/429
and 5xx) are retried a bounded number of times (`FORGE_MAX_RETRIES`, default
2 retries), honoring the provider's `Retry-After` hint and otherwise backing
off exponentially with a capped delay. Auth and other client errors fail
immediately, and cancellation is never swallowed.

Providers may also implement the separate `StreamingProvider` protocol
(`stream(request) -> Iterator[StreamChunk]`) — streaming is an optional
capability, not part of the base `Provider` contract;
`assemble_stream` folds chunks (including fragmented tool calls) into the
equivalent `ModelResponse`. Interactive chat enables streaming when the
underlying provider supports it, printing text as it arrives; one-shot
prompts always use `generate` so their output stays a single clean reply.
The runtime tracks aggregated token usage and total provider request
duration on every `TurnResult` (`usage`, `duration_seconds`), and both chat
and one-shot prompts print a one-line summary (`forge: 42 tokens, 0.42s`,
on stderr) after each turn the provider answered.

Tests use `providers/fake.py` and `httpx.MockTransport`; they never require an
API key or network access. `tests/test_provider_conformance.py` runs one
contract (text, tool calls, request shape, streaming, rate-limit errors)
against the fake, the HTTP adapter, and the retrying wrapper. The live smoke
test is opt-in.

## Agent runtime

`AgentRuntime` owns the provider and turn configuration, while `SessionState`
owns the canonical message history. `run_turn(state, user_text)` appends the
user message, sends the full history to the provider, records the assistant
response, and returns a `TurnResult`.

The runtime inserts a system prompt with the working directory, platform, date,
and Python version. Existing leading system messages are preserved.

Each turn ends with a `StopReason`. A turn completes when the provider returns
an assistant response with no tool calls — it is the presence of tool calls,
not the `finish_reason` string, that keeps the loop going:

| Reason           | Meaning                                      |
|------------------|----------------------------------------------|
| `completed`      | The provider returned a response with no tool calls |
| `max_steps`      | The model-step limit was reached with tool calls still pending |
| `provider_error` | The provider raised a typed error            |
| `cancelled`      | The turn was interrupted (or the cancel event was set) |

Runtime events are emitted to an `EventSink`. The default in-memory sink records
turn, request, response, streamed text deltas, tool-call, compaction, and
completion events. The CLI
uses a stderr sink that reports tool runs/failures and compaction while
keeping stdout reserved for model output, so one-shot answers stay clean.

### Context budgeting and compaction

Token counts are estimates (about four characters per token); no provider
tokenizer is assumed. With `FORGE_MAX_CONTEXT_TOKENS` (or
`--max-context-tokens`) set, the history is compacted before each model
request once it exceeds the budget minus `FORGE_RESERVE_TOKENS`: leading
system messages and the most recent messages are kept, the middle is
replaced by one summary message, and a tool call is never separated from
its result. The default summarizer is deterministic and extractive; a
custom one can be passed to `AgentRuntime(summarizer=...)`, and a failing
summarizer falls back to the extractive summary instead of failing the turn.
Budgets are soft at the edges — a single message larger than the budget is
kept rather than truncated. Step budgets (`--max-steps`) work the same way
per turn.

### Tools

A tool provides a `ToolDefinition` (name, description, JSON-schema
parameters) and an `execute(arguments, context)` method returning the text
the model should see. `FunctionTool` adapts a plain callable, and a
`ToolRegistry` holds the tools a runtime offers:

```python
from forge_agent.tools import FunctionTool, ToolRegistry

registry = ToolRegistry(
    [FunctionTool("echo", lambda args: str(args["text"]), description="Repeat text")]
)
runtime = AgentRuntime(provider, model, tools=registry)
```

When a response requests tool calls, the runtime runs each call in order,
records one `tool` message per call, and asks the model again with those
results in history — so history never ends on an unanswered tool call.
Model output is untrusted: arguments are validated against each tool's
declared schema (required fields, types, enums, bounds, nested
objects/arrays) before dispatch, and unknown tools, invalid arguments, and tools that
raise become error tool results the model can see and recover from, while
cancellation (a set cancel event, `KeyboardInterrupt`, or a tool raising
`ToolCancelledError`) answers pending calls as cancelled and ends the turn.
`TurnResult.tool_results` carries every result recorded during a turn.

#### Built-in tools

The CLI registers workspace-confined built-in tools (paths are resolved,
symlinks included, and anything escaping the workspace root is rejected):

| Tool | Available | Purpose |
|------|-----------|---------|
| `list_files` | by default | List a directory, optionally recursively (capped) |
| `read_file` | by default | Read a UTF-8 text file with line numbers/ranges (size/output capped) |
| `search_text` | by default | Literal text search across workspace files (capped, skips binary/oversized files) |
| `edit_file` / `write_file` | `--enable-edit` | Replace one exact occurrence, or create/overwrite a file (atomic writes) |
| `run_command` | `--enable-run` | Run a shell command in the workspace: timeout, output cap, exit code reported, secret-looking env vars scrubbed, cancellable |

Enablement is the consent mechanism — there are no per-call approval
prompts, so only pass `--enable-edit`/`--enable-run` in workspaces where
model-driven edits/commands are acceptable. `--workspace PATH` selects the
root (default: current directory). `examples/coding_task.py` runs the full
flow offline against a scripted provider, including recovery from a tool
error; the same scenario is covered by `tests/test_e2e_coding.py`.

#### Supported tool-schema subset

Argument validation implements a deliberate subset of JSON Schema:
`type` (a name or list of names; `string`, `integer`, `number`, `boolean`,
`object`, `array`, `null` — booleans are never integers/numbers), `enum`,
`required`, `properties`, `additionalProperties` (boolean or schema),
`items`, `minItems`/`maxItems`, `minLength`/`maxLength`, `pattern`
(unanchored `re.search`), and `minimum`/`maximum`/`exclusiveMinimum`/
`exclusiveMaximum`. Everything else — `allOf`/`anyOf`/`oneOf`/`not`,
`$ref`, `format`, `patternProperties`, `contains`, `multipleOf`, `const`,
and so on — is **ignored**, so arguments that full JSON Schema would reject
may still reach a tool that relies on unsupported keywords. Keep tool
schemas inside the supported subset.

## Local workflow

Sessions persist as one JSON file per session in the sessions directory
(`$XDG_DATA_HOME/forge/sessions`, or `~/.local/share/forge/sessions`;
override with `--sessions-dir` or `FORGE_SESSIONS_DIR`). Saves are atomic,
and a corrupt session file is reported on load and skipped when listing
rather than silently overwritten.

```bash
uv run forge chat                              # new persistent session (id printed)
uv run forge chat --session my-feature         # resume or create "my-feature"
uv run forge chat --continue                   # resume the most recent session
uv run forge --session my-feature "next step"  # one-shot turn in a stored session
uv run forge --list-sessions                   # list sessions (no API key needed)
uv run forge --reset-session my-feature        # delete a stored session
```

Chat always persists: every turn is saved before its outcome is reported,
including provider failures, interruptions, and step-limit stops, and
`/reset` inside chat clears the current session's history in place (keeping
its id). A one-shot prompt without `--session`/`--continue` stays ephemeral
and writes nothing. Listing and resetting sessions work without provider
credentials. Session ids from the CLI are validated so they cannot escape
the sessions directory.

Verified in a real terminal (Groq): session resume via `--continue`,
compaction notices under a small context budget, streamed chat output,
provider failures staying inside the chat loop, and Ctrl-C (exit `130` at
the prompt, turn cancellation mid-request). Known limitations:

- Token counts are heuristic estimates (~4 chars/token), not provider
  tokenizer counts, so a budget is approximate; compaction summarizes with
  a lossy extractive default and may fire on most turns under tight budgets.
- A single message larger than the whole context budget is kept as-is
  (budgets are soft at that edge), so requests can still exceed a model's
  window.
- Streaming is chat-only and only when the provider supports it; one-shot
  prompts wait for the full reply.
- Read/search tools cap file sizes, output, and match counts; search is a
  literal string match, not regex.
- There are no per-call approval prompts: `--enable-edit`/`--enable-run`
  are the consent boundary, and `--enable-run` executes arbitrary shell
  commands in the workspace.

## Deployment

The backend is the same `AgentRuntime` behind an HTTP API. The HTTP layer
owns wire formats only; an application service (`forge_agent/api/service.py`)
owns session lifecycle and turn execution against provider/repository
interfaces, so transports can change without touching provider logic.

```bash
# Local, file-backed sessions:
uv run forge serve --port 8000

# With PostgreSQL (schema migrates automatically on startup):
FORGE_DATABASE_URL=postgresql://forge:forge@localhost:5432/forge uv run forge serve

# Containerized API + database:
cp .env.example .env   # set GROQ_API_KEY / GROQ_MODEL (and FORGE_API_TOKEN)
docker compose up --build
curl http://localhost:8000/healthz
curl http://localhost:8000/readyz
```

### API

| Endpoint | Description |
|---|---|
| `GET /healthz` | Liveness: `{status, version}` (unauthenticated) |
| `GET /readyz` | Readiness: connector health (session repository ping); 503 when not ready (unauthenticated) |
| `POST /sessions` | Create a session (`{"session_id": "…"}` optional); 201 created, 200 if it already exists |
| `GET /sessions` | List session summaries, newest first |
| `GET /sessions/{id}` | Session record: messages, per-turn audit records, timestamps |
| `DELETE /sessions/{id}` | Delete a session (409 while a turn is active) |
| `POST /sessions/{id}/turns` | Send a turn (`{"content": "…"}`); returns stop reason, content, steps, usage, duration, tool results |
| `POST /sessions/{id}/cancel` | Request cancellation of the active turn (`{active, cancelling}`) |

When `FORGE_API_TOKEN` is set, all but the health endpoints require
`Authorization: Bearer <token>`. A turn is persisted whatever its outcome
(completed, provider error, cancelled, max steps).

**Streaming:** send `{"content": "…", "stream": true}` to the turns
endpoint to receive Server-Sent Events instead of one JSON response:
`text_delta` (partial text, when the provider streams), `tool_call_requested`,
`tool_call_completed`, `context_compacted`, a final `turn_completed`
carrying the same turn view as the JSON response, then `done`. Errors
before the first frame use normal HTTP status codes; mid-stream failures
arrive as an `error` event.

### Persistence and data model

Sessions are stored behind the `SessionRepository` interface with two
implementations: the local JSON file store (default) and PostgreSQL
(selected by `FORGE_DATABASE_URL`). Stored per session: the full
normalized message history as JSON (user/assistant messages, tool calls,
and tool results are all messages), created/updated timestamps, and one
audit record per turn — turn id, start/finish timestamps, stop reason,
steps, prompt/completion/total tokens, duration, and per-tool outcomes
(name, status, content, error). PostgreSQL migrations are versioned,
applied in order on startup, and tracked in `forge_schema_migrations`;
re-running them is a no-op.

### Connectors, telemetry, and audit

A **connector** is a long-lived outbound integration with a managed
lifecycle (start → health → stop) — e.g. the session repository, a future
database, MCP server, or webhook sink. Providers (per-request) and tools
(per-call) are separate extension points and are not connectors.
`ConnectorRegistry` isolates failures so one bad connector cannot stop
the others; `/readyz` aggregates their health.

Operational telemetry is ephemeral and separate from durable audit data:

| Telemetry (logs/traces/metrics) | Durable audit (repository) |
|---|---|
| Structured JSON logs for turns, tools, compaction, failures, persistence | Session messages incl. tool calls/results |
| OpenTelemetry spans: `forge.turn`, `forge.provider.call`, `forge.tool.<name>` | Per-turn records: timestamps, stop reason, steps, usage, duration, tool outcomes |
| Metrics: `forge.turns`, `forge.provider.requests`, `forge.tool.calls`, durations, tokens | Session created/updated timestamps |

Logs are JSON lines on stderr (`forge serve` configures them); traces and
metrics use the OpenTelemetry API with no-op defaults until an SDK/exporter
is configured in-process.

### Diagrams

```mermaid
flowchart LR
    client[HTTP client / CLI] --> api["api/http_server<br/>routes, auth, SSE"]
    api --> service["api/service<br/>AgentService"]
    service --> runtime["AgentRuntime + loop"]
    runtime --> provider["Provider<br/>(retries, streaming)"]
    runtime --> tools["ToolRegistry<br/>(built-in/custom)"]
    service --> repo["SessionRepository"]
    repo --> files["FileSessionStore"]
    repo --> pg["PostgresSessionStore"]
    runtime -.->|events| obs["LoggingEventSink<br/>+ OTel spans/metrics"]
    service -.-> connectors["ConnectorRegistry<br/>(repository health)"]
```

```mermaid
flowchart TB
    user[Developer] -->|"docker compose up"| compose[Compose]
    compose --> api2["api container<br/>forge serve :8000"]
    compose --> db[("db container<br/>postgres:16")]
    api2 -->|"FORGE_DATABASE_URL"| db
    api2 --> cloud["Groq API<br/>(or host Ollama)"]
    api2 --> vol["optional workspace volume"]
```

### Operations and troubleshooting

- **Startup/migrations:** no manual migration step — startup applies
  pending migrations and records them in `forge_schema_migrations`.
- **Health:** `curl localhost:8000/healthz` (liveness) and `/readyz`
  (repository ping via connectors). In Docker, the image healthcheck
  polls `/healthz`.
- **Logs:** `docker compose logs -f api` (JSON lines: turn/tool/provider/
  persistence events with session ids and outcomes).
- **Reset local data:** `docker compose down -v` deletes the Postgres
  volume (sessions included) — development only.
- **401s:** set `FORGE_API_TOKEN` consistently; health endpoints stay open.
- **Provider errors in turns** return HTTP 200 with
  `stop_reason: "provider_error"` — the turn is still persisted and the
  session remains usable.
- **Ollama from Compose:** set `FORGE_PROVIDER=ollama`,
  `FORGE_BASE_URL=http://host.docker.internal:11434/v1`, and uncomment
  `extra_hosts` in `docker-compose.yml`.
- The stdlib HTTP server is threaded but intentionally simple; put a real
  reverse proxy in front for internet-facing deployments.

## Project structure

```text
src/forge_agent/
├── __init__.py        # Package metadata
├── __main__.py        # python -m forge_agent entry point
├── cli.py             # Argument parsing, composition root, exit codes
├── config.py          # Pydantic config, presets, env loading
├── messages.py        # Normalized messages, tool calls, and tool definitions
├── tools.py           # Tool interface, registry, and result lifecycle
├── builtin_tools.py   # Workspace-confined built-in tools
├── sessions.py        # Session records, turn audit records, file store
├── postgres_sessions.py  # PostgreSQL session repository + migrations
├── connectors.py      # Connector lifecycle protocol and registry
├── observability.py   # Structured logging, traces, and metrics
├── api/
│   ├── service.py     # AgentService: sessions, turns, cancellation
│   └── http_server.py # HTTP/SSE transport, auth, health endpoints
├── providers/
│   ├── __init__.py    # Shared provider exports
│   ├── base.py        # Provider protocol, models, error taxonomy
│   ├── fake.py        # Scripted fake provider
│   ├── retry.py       # Bounded retry policy wrapper
│   └── openai_compat.py  # HTTPX adapter for OpenAI-compatible APIs
└── runtime/
    ├── __init__.py    # Runtime exports
    ├── agent.py       # AgentRuntime and turn orchestration
    ├── context.py     # Token estimates, budgets, and compaction
    ├── events.py      # Event types and sinks
    ├── loop.py        # Model-step loop and stop reasons
    ├── prompts.py     # Environment-aware system prompt
    └── state.py       # SessionState and ConversationState
examples/
└── coding_task.py     # Offline end-to-end coding demo (scripted provider)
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
├── test_context.py
├── test_messages.py
├── test_observability.py
├── test_openai_compat.py
├── test_postgres_sessions.py
├── test_provider_conformance.py
├── test_retry.py
├── test_runtime.py
├── test_sessions.py
└── test_tools.py
Dockerfile / docker-compose.yml / .dockerignore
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
