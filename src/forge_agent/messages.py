"""Normalized chat messages shared by every provider."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

MessageRole = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """A single chat message in Forge's provider-neutral format."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: MessageRole
    content: str
    name: str | None = None
    tool_call_id: str | None = None


__all__ = ["Message", "MessageRole"]
