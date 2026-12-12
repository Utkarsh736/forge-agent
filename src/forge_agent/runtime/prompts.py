"""Construction of the default agent system prompt."""

from __future__ import annotations

import platform as platform_module
from datetime import date
from pathlib import Path


def build_system_prompt(
    *,
    cwd: str | Path | None = None,
    platform_name: str | None = None,
    today: date | None = None,
) -> str:
    """Build a system prompt with stable, useful environment context.

    The optional arguments keep the prompt testable without changing process
    state or depending on the machine running the tests.
    """
    working_directory = Path.cwd() if cwd is None else Path(cwd)
    system = platform_module.system() if platform_name is None else platform_name
    current_date = date.today() if today is None else today

    return "\n".join(
        [
            "You are Forge, a terminal-based coding agent.",
            "Help with software tasks directly and keep responses concise.",
            "",
            "Environment:",
            f"- Working directory: {working_directory}",
            f"- Platform: {system}",
            f"- Date: {current_date.isoformat()}",
            f"- Python: {platform_module.python_version()}",
        ]
    )


__all__ = ["build_system_prompt"]
