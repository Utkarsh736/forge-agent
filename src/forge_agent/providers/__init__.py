"""Model provider implementations and their shared interface."""

from __future__ import annotations

from typing import Protocol


class Provider(Protocol):
    """Minimal interface implemented by model providers."""

    def ask(self, prompt: str) -> str:
        """Return the model response for a single prompt."""
        ...


__all__ = ["Provider"]
