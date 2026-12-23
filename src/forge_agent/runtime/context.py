"""Context-window budgeting and conversation compaction.

Token counts are estimates (roughly four characters per token plus a
per-message overhead); no provider tokenizer is assumed. When a history
exceeds the effective budget, the oldest middle messages are replaced by a
single summary message while the leading system prompt and the most recent
messages are kept. The cut never separates an assistant tool call from its
tool result: if the recent suffix would start with a tool message, the
suffix grows backward to include the call it answers.

Budgets are soft at the edges: a single message (or the system prompt)
larger than the whole budget is kept as-is rather than silently truncated.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from forge_agent.messages import Message

MESSAGE_OVERHEAD_TOKENS = 4
_CHARS_PER_TOKEN = 4
_EXCERPT_LIMIT = 120
_MIN_SUMMARY_TOKENS = 32
_MAX_SUMMARY_TOKENS = 256

Summarizer = Callable[[Sequence[Message]], str]


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / _CHARS_PER_TOKEN))


def estimate_message_tokens(message: Message) -> int:
    tokens = MESSAGE_OVERHEAD_TOKENS + estimate_text_tokens(message.content)
    if message.name:
        tokens += estimate_text_tokens(message.name)
    if message.tool_call_id:
        tokens += estimate_text_tokens(message.tool_call_id)
    for call in message.tool_calls:
        tokens += (
            MESSAGE_OVERHEAD_TOKENS
            + estimate_text_tokens(call.name)
            + estimate_text_tokens(call.arguments)
        )
    return tokens


def estimate_tokens(messages: Iterable[Message]) -> int:
    return sum(estimate_message_tokens(message) for message in messages)


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """Token budget for one model request's message history.

    ``reserve_tokens`` is held back from ``max_tokens`` for the model's
    reply, so compaction targets ``max_tokens - reserve_tokens``.
    """

    max_tokens: int | None = None
    reserve_tokens: int = 0

    def __post_init__(self) -> None:
        if self.max_tokens is not None and self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than zero")
        if self.reserve_tokens < 0:
            raise ValueError("reserve_tokens must not be negative")
        if self.max_tokens is not None and self.reserve_tokens >= self.max_tokens:
            raise ValueError("reserve_tokens must be less than max_tokens")

    @property
    def enabled(self) -> bool:
        return self.max_tokens is not None

    @property
    def effective_tokens(self) -> int | None:
        if self.max_tokens is None:
            return None
        return self.max_tokens - self.reserve_tokens


@dataclass(frozen=True, slots=True)
class CompactionOutcome:
    """The result of one compaction pass over a history."""

    messages: tuple[Message, ...]
    compacted_messages: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    summarized: bool = False


def extractive_summary(messages: Sequence[Message]) -> str:
    """Deterministic default summary: one truncated line per message."""
    lines = [f"Summary of {len(messages)} earlier messages:"]
    for message in messages:
        text = " ".join(message.content.split())
        if message.tool_calls:
            calls = ", ".join(
                f"{call.name}({call.arguments})" for call in message.tool_calls
            )
            text = " ".join(part for part in (text, f"tool calls: {calls}") if part)
        if len(text) > _EXCERPT_LIMIT:
            text = f"{text[:_EXCERPT_LIMIT]}…"
        label = message.tool_call_id or message.name or message.role
        lines.append(f"- {message.role} ({label}): {text or '(empty)'}")
    return "\n".join(lines)


def compact_messages(
    messages: Sequence[Message],
    budget: ContextBudget,
    *,
    summarizer: Summarizer | None = None,
) -> CompactionOutcome:
    """Compact ``messages`` to fit ``budget`` where possible.

    Returns the input unchanged when the budget is disabled, already fits,
    or there is nothing compactable (only system messages, or a single
    oversized final message). A summarizer that raises or returns blank
    text falls back to :func:`extractive_summary`.
    """
    original = tuple(messages)
    tokens_before = estimate_tokens(original)
    effective = budget.effective_tokens
    if effective is None or tokens_before <= effective:
        return CompactionOutcome(
            original, tokens_before=tokens_before, tokens_after=tokens_before
        )

    prefix_end = 0
    while prefix_end < len(original) and original[prefix_end].role == "system":
        prefix_end += 1
    prefix = original[:prefix_end]
    if prefix_end >= len(original):
        return CompactionOutcome(
            original, tokens_before=tokens_before, tokens_after=tokens_before
        )

    prefix_tokens = estimate_tokens(prefix)
    remaining = effective - prefix_tokens
    summary_allowance = _summary_allowance(remaining)
    suffix_budget = max(0, remaining - summary_allowance)

    suffix_start = len(original)
    suffix_tokens = 0
    while suffix_start > prefix_end + 1:
        message_tokens = estimate_message_tokens(original[suffix_start - 1])
        if suffix_tokens + message_tokens > suffix_budget and suffix_start < len(
            original
        ):
            break
        suffix_tokens += message_tokens
        suffix_start -= 1

    if suffix_start == len(original):
        suffix_start -= 1

    # Never start the suffix with a tool result whose call was compacted away.
    while (
        suffix_start > prefix_end
        and suffix_start < len(original)
        and original[suffix_start].role == "tool"
    ):
        suffix_start -= 1

    middle = original[prefix_end:suffix_start]
    if not middle:
        return CompactionOutcome(
            original, tokens_before=tokens_before, tokens_after=tokens_before
        )

    summary_text = _summarize(middle, summarizer)
    header = f"Conversation summary of {len(middle)} earlier messages:\n"
    body_budget = max(
        0,
        (summary_allowance - MESSAGE_OVERHEAD_TOKENS) * _CHARS_PER_TOKEN - len(header),
    )
    if len(summary_text) > body_budget:
        summary_text = summary_text[:body_budget].rstrip() + "…"
    summary = Message(role="system", content=f"{header}{summary_text}")

    compacted = prefix + (summary,) + original[suffix_start:]
    return CompactionOutcome(
        messages=compacted,
        compacted_messages=len(middle),
        tokens_before=tokens_before,
        tokens_after=estimate_tokens(compacted),
        summarized=True,
    )


def _summary_allowance(remaining: int) -> int:
    if remaining <= 0:
        return 0
    return max(_MIN_SUMMARY_TOKENS, min(_MAX_SUMMARY_TOKENS, remaining // 8))


def _summarize(messages: Sequence[Message], summarizer: Summarizer | None) -> str:
    if summarizer is not None:
        try:
            text = summarizer(messages)
        except Exception:  # a broken summarizer must not break the turn
            text = ""
        if isinstance(text, str) and text.strip():
            return text.strip()
    return extractive_summary(messages)


__all__ = [
    "ContextBudget",
    "CompactionOutcome",
    "Summarizer",
    "compact_messages",
    "estimate_message_tokens",
    "estimate_text_tokens",
    "estimate_tokens",
    "extractive_summary",
]
