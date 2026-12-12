"""Command-line entry point and composition root for Forge."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence

from forge_agent.config import (
    ConfigError,
    ProviderConfig,
    load_config,
    load_env,
)
from forge_agent.providers import Provider
from forge_agent.providers.openai_compat import OpenAICompatibleProvider
from forge_agent.runtime import AgentRuntime, SessionState, StopReason, TurnResult

ProviderFactory = Callable[[ProviderConfig], Provider]

CHAT_COMMAND = "chat"
_EXIT_COMMANDS = frozenset({"/exit", "/quit"})
_MAX_STEPS_MESSAGE = "forge: stopped after reaching the maximum number of steps."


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


def _is_chat(args: argparse.Namespace) -> bool:
    if args.chat:
        return True

    if args.prompt and args.prompt[0] == CHAT_COMMAND:
        args.prompt = args.prompt[1:]
        return True

    return False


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

    if result.stop_reason is StopReason.MAX_STEPS:
        print(_MAX_STEPS_MESSAGE, file=sys.stderr)
        return 1

    return 0


def _run_chat(runtime: AgentRuntime) -> int:
    """Run the interactive chat loop until the user exits or input ends."""
    state = runtime.start_session()
    print("Forge chat. Type /exit to quit or /reset to clear the conversation.")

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
            print("Conversation reset.")
            continue
        if text.startswith("/"):
            print(
                f"forge: unknown command {text}. Use /exit or /reset.",
                file=sys.stderr,
            )
            continue

        result = runtime.run_turn(state, text)

        if result.stop_reason is StopReason.PROVIDER_ERROR:
            print(
                f"forge: {result.error or 'provider request failed'}",
                file=sys.stderr,
            )
            continue
        if result.stop_reason is StopReason.CANCELLED:
            print()
            continue

        if result.message is not None:
            print(result.message.content)
        if result.stop_reason is StopReason.MAX_STEPS:
            print(_MAX_STEPS_MESSAGE, file=sys.stderr)


def main(
    argv: Sequence[str] | None = None,
    *,
    provider_factory: ProviderFactory | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Run the CLI and return a process exit code.

    ``provider_factory`` and ``environ`` are injectable so the CLI can be tested
    without network access or a developer's real environment.
    """
    args = parse_args(argv)
    chat_mode = _is_chat(args)

    if environ is None:
        load_env()

    try:
        config = load_config(
            environ=environ,
            provider=args.provider,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            timeout=args.timeout,
        )
    except ConfigError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 2

    factory = provider_factory or _default_provider_factory
    provider = factory(config.provider)

    try:
        runtime = AgentRuntime(provider, config.provider.model)

        if chat_mode:
            return _run_chat(runtime)

        try:
            prompt = _read_prompt(args)
        except KeyboardInterrupt:
            print(file=sys.stderr)
            return 130

        if not prompt:
            print("forge: enter a prompt.", file=sys.stderr)
            return 2

        return _report_turn(runtime.run_turn(SessionState(), prompt))
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()
