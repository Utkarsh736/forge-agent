"""Conversation state owned by the caller and mutated by the runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Self

from forge_agent.messages import Message


@dataclass(slots=True)
class SessionState:
    """Canonical message history for one session.

    The runtime treats this object as the source of truth. Keeping it separate
    from :class:`~forge_agent.runtime.agent.AgentRuntime` makes it easy to
    inspect, reset, or persist a conversation without recreating dependencies.
    """

    messages: list[Message] = field(default_factory=list)

    def append(self, message: Message) -> Message:
        """Append a message and return it."""
        self.messages.append(message)
        return message

    add_message = append

    def add_system(self, content: str) -> Message:
        return self.append(Message(role="system", content=content))

    def add_user(self, content: str) -> Message:
        return self.append(Message(role="user", content=content))

    def add_assistant(self, content: str) -> Message:
        return self.append(Message(role="assistant", content=content))

    def clear(self) -> None:
        """Remove every message from the session."""
        self.messages.clear()

    def copy(self) -> Self:
        """Return a shallow copy with an independent message list."""
        return type(self)(messages=list(self.messages))

    def last(self) -> Message | None:
        """Return the most recent message, if any."""
        return self.messages[-1] if self.messages else None

    def __len__(self) -> int:
        return len(self.messages)


ConversationState = SessionState


__all__ = ["ConversationState", "SessionState"]
