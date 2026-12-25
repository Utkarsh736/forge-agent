"""Command-line entry point and composition root for Forge."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TextIO

from forge_agent.api import AgentService
from forge_agent.api.http_server import run_server
from forge_agent.builtin_tools import Workspace, default_tool_registry
from forge_agent.config import (
    ConfigError,
    ProviderConfig,
    load_config,
    load_env,
    resolve_database_url,
    resolve_sessions_dir,
)
from forge_agent.observability import configure_logging
from forge_agent.postgres_sessions import PostgresSessionStore
from forge_agent.providers import Provider, StreamingProvider
from forge_agent.providers.openai_compat import OpenAICompatibleProvider
from forge_agent.providers.retry import RetryingProvider, RetryPolicy
from forge_agent.runtime import (
    AgentRuntime,
    ContextBudget,
    SessionState,
    StopReason,
    TurnResult,
)
from forge_agent.runtime.events import AgentEvent, EventType
from forge_agent.sessions import (
    FileSessionStore,
    SessionNotFoundError,
    SessionStore,
    SessionStoreError,
)
from forge_agent.tools import ToolError

ProviderFactory = Callable[[ProviderConfig], Provider]

CHAT_COMMAND = "chat"
SERVE_COMMAND = "serve"
_EXIT_COMMANDS = frozenset({"/exit", "/quit"})
_MAX_STEPS_MESSAGE = "forge: stopped after reaching the maximum number of steps."


class _ProgressEventSink:
    """Terminal progress on stderr, keeping stdout for model output.

    Only tool runs/failures and compaction are reported on stderr;
    ordinary model waits stay quiet so one-shot output remains exactly
    the reply. When a text stream is given (interactive chat), streamed
    text deltas are written to it as they arrive.
    """

    def __init__(self, stream: TextIO, text_stream: TextIO | None = None) -> None:
        self._stream = stream
        self._text_stream = text_stream

    def emit(self, event: AgentEvent) -> None:
        if event.type is EventType.TEXT_DELTA and self._text_stream is not None:
            self._text_stream.write(event.text_delta)
            self._text_stream.flush()
        elif event.type is EventType.TOOL_CALL_REQUESTED and event.tool_name:
            print(f"Running {event.tool_name}…", file=self._stream)
        elif event.type is EventType.TOOL_CALL_COMPLETED and event.tool_name:
            if event.tool_status == "error":
                print(
                    f"{event.tool_name} failed: {event.error or 'unknown error'}",
                    file=self._stream,
                )
            elif event.tool_status == "cancelled":
                print(f"{event.tool_name} cancelled.", file=self._stream)
        elif event.type is EventType.CONTEXT_COMPACTED and event.compacted_messages:
            print(
                "Compacted conversation: "
                f"summarized {event.compacted_messages} earlier messages.",
                file=self._stream,
            )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="forge",
        description="Send a prompt to the configured model provider.",
    )
    parser.add_argument("prompt", nargs="*", help="Prompt to send to the model")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Start an interactive chat session",
    )
    parser.add_argument(
        "--session",
        metavar="ID",
        help="Resume (or create) the persistent session with this ID",
    )
    parser.add_argument(
        "--continue",
        dest="continue_session",
        action="store_true",
        help="Resume the most recently updated persistent session",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="List persistent sessions and exit",
    )
    parser.add_argument(
        "--reset-session",
        metavar="ID",
        help="Delete the persistent session with this ID and exit",
    )
    parser.add_argument(
        "--sessions-dir",
        metavar="PATH",
        help="Override FORGE_SESSIONS_DIR (persistent session storage directory)",
    )
    parser.add_argument(
        "--workspace",
        metavar="PATH",
        help="Workspace root for built-in tools (default: current directory)",
    )
    parser.add_argument(
        "--enable-edit",
        action="store_true",
        help="Register the file editing tools (edit_file, write_file)",
    )
    parser.add_argument(
        "--enable-run",
        action="store_true",
        help="Register the command execution tool (run_command)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        metavar="N",
        help="Override FORGE_MAX_STEPS (model steps per turn)",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        metavar="N",
        help="Override FORGE_MAX_CONTEXT_TOKENS (estimated context budget)",
    )
    parser.add_argument(
        "--reserve-tokens",
        type=int,
        metavar="N",
        help="Override FORGE_RESERVE_TOKENS (tokens held back for the reply)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        metavar="N",
        help="Override FORGE_MAX_RETRIES (retries after a transient provider failure)",
    )
    parser.add_argument(
        "--host",
        metavar="HOST",
        help="Override FORGE_HOST (API bind address for `forge serve`)",
    )
    parser.add_argument(
        "--port",
        type=int,
        metavar="N",
        help="Override FORGE_PORT (API port for `forge serve`)",
    )
    parser.add_argument(
        "--database-url",
        metavar="URL",
        help="Override FORGE_DATABASE_URL/DATABASE_URL (PostgreSQL session store)",
    )
    parser.add_argument(
        "--api-token",
        metavar="TOKEN",
        help="Override FORGE_API_TOKEN (bearer token required by the API)",
    )
    parser.add_argument(
        "--provider",
        metavar="NAME",
        help="Override FORGE_PROVIDER (provider preset name)",
    )
    parser.add_argument(
        "--base-url",
        metavar="URL",
        help="Override FORGE_BASE_URL (OpenAI-compatible API root)",
    )
    parser.add_argument(
        "--api-key",
        metavar="KEY",
        help="Override the provider API key for this invocation",
    )
    parser.add_argument(
        "--model",
        metavar="MODEL",
        help="Override the provider model for this invocation",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        metavar="SECONDS",
        help="Override the provider request timeout for this invocation",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments separately from execution."""
    return build_parser().parse_args(argv)


def _default_provider_factory(config: ProviderConfig) -> Provider:
    return OpenAICompatibleProvider(config)


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt:
        return " ".join(args.prompt).strip()

    try:
        return input("You: ").strip()
    except EOFError:
        return ""


def _is_serve(args: argparse.Namespace) -> bool:
    if args.prompt and args.prompt[0] == SERVE_COMMAND:
        args.prompt = args.prompt[1:]
        return True
    return False


def _is_chat(args: argparse.Namespace) -> bool:
    if args.chat:
        return True

    if args.prompt and args.prompt[0] == CHAT_COMMAND:
        args.prompt = args.prompt[1:]
        return True

    return False


def _flag_error(
    args: argparse.Namespace, chat_mode: bool, serve_mode: bool = False
) -> str | None:
    if serve_mode and (
        args.prompt
        or chat_mode
        or args.session
        or args.continue_session
        or args.list_sessions
        or args.reset_session
    ):
        return "`forge serve` cannot be combined with a prompt, chat, --session, --continue, --list-sessions, or --reset-session."
    if args.list_sessions and (
        args.prompt
        or chat_mode
        or args.session
        or args.continue_session
        or args.reset_session
    ):
        return "--list-sessions cannot be combined with a prompt, chat, --session, --continue, or --reset-session."
    if args.reset_session and (
        args.prompt or chat_mode or args.session or args.continue_session
    ):
        return "--reset-session cannot be combined with a prompt, chat, --session, or --continue."
    if args.session and args.continue_session:
        return "--session and --continue cannot be combined."
    return None


def _list_sessions(store: SessionStore) -> int:
    try:
        summaries = store.list()
    except SessionStoreError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 1
    if not summaries:
        print("No sessions found.")
        return 0
    for summary in summaries:
        updated = summary.updated_at.strftime("%Y-%m-%d %H:%M UTC")
        print(
            f"{summary.id}  {updated}  {summary.message_count} messages  {summary.title}"
        )
    return 0


def _reset_session(store: SessionStore, session_id: str) -> int:
    try:
        store.delete(session_id)
    except SessionNotFoundError:
        print(f"forge: no such session: {session_id}", file=sys.stderr)
        return 2
    except SessionStoreError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 1
    print(f"Session {session_id} reset.")
    return 0


def _open_session(
    store: SessionStore,
    runtime: AgentRuntime,
    *,
    session_id: str | None,
    continue_session: bool,
    persistent: bool,
) -> tuple[str | None, SessionState]:
    """Resolve which session to run in: resumed, continued, new, or ephemeral.

    Chat is always persistent (a fresh generated id when none is named).
    One-shot prompts are ephemeral unless --session/--continue is given.
    An explicitly named session that does not exist yet is created; a
    corrupt stored session is an error rather than a silent overwrite.
    """
    if session_id is not None:
        try:
            record = store.load(session_id)
        except SessionNotFoundError:
            return session_id, runtime.start_session()
        return session_id, SessionState(messages=list(record.messages))

    if continue_session:
        latest = store.latest()
        if latest is not None:
            record = store.load(latest.id)
            return latest.id, SessionState(messages=list(record.messages))
        new_id = store.new_id()
        return new_id, runtime.start_session()

    if persistent:
        new_id = store.new_id()
        return new_id, runtime.start_session()

    return None, SessionState()


def _save_session(
    store: SessionStore, session_id: str | None, state: SessionState
) -> None:
    """Persist current history under ``session_id`` when persistent.

    Save failures are reported but never mask the turn's own outcome.
    """
    if session_id is None:
        return
    try:
        store.save_messages(session_id, state.messages)
    except SessionStoreError as exc:
        print(f"forge: could not save session '{session_id}': {exc}", file=sys.stderr)


def _report_turn(result: TurnResult) -> int:
    """Print a one-shot turn result and return its process exit code."""
    if result.stop_reason is StopReason.PROVIDER_ERROR:
        print(f"forge: {result.error or 'provider request failed'}", file=sys.stderr)
        return 1

    if result.stop_reason is StopReason.CANCELLED:
        print(file=sys.stderr)
        return 130

    if result.message is not None:
        print(result.message.content)

    _print_usage(result)

    if result.stop_reason is StopReason.MAX_STEPS:
        print(_MAX_STEPS_MESSAGE, file=sys.stderr)
        return 1

    return 0


def _print_usage(result: TurnResult) -> None:
    parts: list[str] = []
    if result.usage is not None:
        parts.append(f"{result.usage.total_tokens} tokens")
    if result.duration_seconds > 0:
        seconds = result.duration_seconds
        parts.append(
            f"{seconds:.2f}s" if seconds >= 1 else f"{round(seconds * 1000):.0f}ms"
        )
    if parts:
        print(f"forge: {', '.join(parts)}", file=sys.stderr)


def _run_chat(
    runtime: AgentRuntime,
    *,
    store: SessionStore,
    session_id: str | None,
    state: SessionState,
    streamed: bool = False,
) -> int:
    """Run the interactive chat loop until the user exits or input ends.

    Every turn is persisted before its outcome is reported, including
    provider failures, cancellations, and step-limit stops, so the stored
    history always matches what the user saw.
    """
    print(
        f"Forge chat. Session: {session_id}. "
        "Type /exit to quit or /reset to clear the conversation."
    )

    while True:
        try:
            line = input("You: ")
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            return 130

        text = line.strip()
        if not text:
            continue

        command = text.lower()
        if command in _EXIT_COMMANDS:
            return 0
        if command == "/reset":
            runtime.reset(state)
            _save_session(store, session_id, state)
            print("Conversation reset.")
            continue
        if text.startswith("/"):
            print(
                f"forge: unknown command {text}. Use /exit or /reset.",
                file=sys.stderr,
            )
            continue

        try:
            result = runtime.run_turn(state, text)
        except KeyboardInterrupt:
            _save_session(store, session_id, state)
            print()
            continue
        _save_session(store, session_id, state)

        if streamed:
            print()  # terminate the streamed partial line
        if result.stop_reason is StopReason.PROVIDER_ERROR:
            print(
                f"forge: {result.error or 'provider request failed'}",
                file=sys.stderr,
            )
            continue
        if result.stop_reason is StopReason.CANCELLED:
            if not streamed:
                print()
            continue

        if not streamed and result.message is not None:
            print(result.message.content)
        _print_usage(result)
        if result.stop_reason is StopReason.MAX_STEPS:
            print(_MAX_STEPS_MESSAGE, file=sys.stderr)


def _make_store(
    environ: Mapping[str, str] | None, args: argparse.Namespace
) -> SessionStore:
    database_url = resolve_database_url(environ, args.database_url)
    if database_url:
        return PostgresSessionStore(database_url)
    return FileSessionStore(resolve_sessions_dir(environ, args.sessions_dir))


def main(
    argv: Sequence[str] | None = None,
    *,
    provider_factory: ProviderFactory | None = None,
    environ: Mapping[str, str] | None = None,
    session_store: SessionStore | None = None,
) -> int:
    """Run the CLI and return a process exit code.

    ``provider_factory``, ``environ``, and ``session_store`` are injectable
    so the CLI can be tested without network access or a developer's real
    environment or session directory.
    """
    args = parse_args(argv)
    serve_mode = _is_serve(args)
    chat_mode = False if serve_mode else _is_chat(args)

    if environ is None:
        load_env()

    error = _flag_error(args, chat_mode, serve_mode)
    if error is not None:
        print(f"forge: {error}", file=sys.stderr)
        return 2

    try:
        store: SessionStore = session_store or _make_store(environ, args)
    except SessionStoreError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 1

    if args.list_sessions:
        return _list_sessions(store)
    if args.reset_session:
        return _reset_session(store, args.reset_session)

    try:
        config = load_config(
            environ=environ,
            provider=args.provider,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            timeout=args.timeout,
            sessions_dir=args.sessions_dir,
            max_steps=args.max_steps,
            max_context_tokens=args.max_context_tokens,
            reserve_tokens=args.reserve_tokens,
            max_retries=args.max_retries,
            database_url=args.database_url,
            api_token=args.api_token,
            host=args.host,
            port=args.port,
        )
    except ConfigError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 2

    if session_store is None:
        try:
            store = (
                PostgresSessionStore(config.database_url)
                if config.database_url
                else FileSessionStore(config.sessions_dir)
            )
        except SessionStoreError as exc:
            print(f"forge: {exc}", file=sys.stderr)
            return 1

    try:
        workspace = Workspace(args.workspace or Path.cwd())
    except ToolError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 2

    factory = provider_factory or _default_provider_factory
    inner_provider = factory(config.provider)
    provider = RetryingProvider(
        inner_provider,
        RetryPolicy(max_attempts=config.max_retries + 1),
    )
    streaming = chat_mode and isinstance(inner_provider, StreamingProvider)

    try:
        if serve_mode:
            configure_logging()
            service = AgentService(
                provider,
                config.provider.model,
                store,  # type: ignore[arg-type]
                max_steps=config.max_steps,
                tools=default_tool_registry(
                    workspace,
                    include_edit=args.enable_edit,
                    include_run=args.enable_run,
                ),
                context_budget=ContextBudget(
                    max_tokens=config.max_context_tokens,
                    reserve_tokens=config.reserve_tokens,
                ),
            )
            run_server(
                service,
                config.host,
                config.port,
                api_token=config.api_token.get_secret_value()
                if config.api_token is not None
                else None,
            )
            return 0

        runtime = AgentRuntime(
            provider,
            config.provider.model,
            max_steps=config.max_steps,
            event_sink=_ProgressEventSink(
                sys.stderr, sys.stdout if streaming else None
            ),
            context_budget=ContextBudget(
                max_tokens=config.max_context_tokens,
                reserve_tokens=config.reserve_tokens,
            ),
            streaming=streaming,
            tools=default_tool_registry(
                workspace,
                include_edit=args.enable_edit,
                include_run=args.enable_run,
            ),
        )

        try:
            session_id, state = _open_session(
                store,
                runtime,
                session_id=args.session,
                continue_session=args.continue_session,
                persistent=chat_mode,
            )
        except SessionStoreError as exc:
            print(f"forge: {exc}", file=sys.stderr)
            return 2

        if chat_mode:
            return _run_chat(
                runtime,
                store=store,
                session_id=session_id,
                state=state,
                streamed=streaming,
            )

        try:
            prompt = _read_prompt(args)
        except KeyboardInterrupt:
            print(file=sys.stderr)
            return 130

        if not prompt:
            print("forge: enter a prompt.", file=sys.stderr)
            return 2

        try:
            result = runtime.run_turn(state, prompt)
        except KeyboardInterrupt:
            _save_session(store, session_id, state)
            print(file=sys.stderr)
            return 130
        _save_session(store, session_id, state)

        return _report_turn(result)
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()


__all__ = ["build_parser", "main", "parse_args"]
