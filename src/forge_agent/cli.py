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
from forge_agent.providers.groq import GroqProvider

ProviderFactory = Callable[[ProviderConfig], Provider]


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="forge",
        description="Send a prompt to the configured model provider.",
    )
    parser.add_argument("prompt", nargs="*", help="Prompt to send to the model")
    parser.add_argument(
        "--api-key",
        metavar="KEY",
        help="Override GROQ_API_KEY for this invocation",
    )
    parser.add_argument(
        "--model",
        metavar="MODEL",
        help="Override GROQ_MODEL for this invocation",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        metavar="SECONDS",
        help="Override GROQ_TIMEOUT for this invocation",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments separately from execution."""
    return build_parser().parse_args(argv)


def _default_provider_factory(config: ProviderConfig) -> Provider:
    return GroqProvider(config)


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt:
        return " ".join(args.prompt).strip()

    try:
        return input("You: ").strip()
    except EOFError:
        return ""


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

    if environ is None:
        load_env()

    try:
        config = load_config(
            environ=environ,
            api_key=args.api_key,
            model=args.model,
            timeout=args.timeout,
        )
    except ConfigError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 2

    try:
        prompt = _read_prompt(args)
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130

    if not prompt:
        print("forge: enter a prompt.", file=sys.stderr)
        return 2

    factory = provider_factory or _default_provider_factory
    provider = factory(config.provider)

    try:
        response = provider.ask(prompt)
    except RuntimeError as exc:
        print(f"forge: {exc}", file=sys.stderr)
        return 1

    print(response)
    return 0
