from __future__ import annotations

from collections.abc import Sequence

import pytest

from forge_agent.messages import Message, ToolCall
from forge_agent.runtime.context import (
    ContextBudget,
    compact_messages,
    estimate_message_tokens,
    estimate_tokens,
    extractive_summary,
)


def msg(role: str, content: str, **kwargs: object) -> Message:
    return Message(role=role, content=content, **kwargs)  # type: ignore[arg-type]


def history(*contents: str) -> list[Message]:
    return [msg("system", "prompt")] + [msg("user", c) for c in contents]


def test_token_estimates_grow_with_content() -> None:
    small = estimate_message_tokens(msg("user", "hi"))
    large = estimate_message_tokens(msg("user", "hi " * 100))

    assert 0 < small < large
    assert estimate_tokens([]) == 0
    assert estimate_message_tokens(msg("user", "")) >= 0


def test_budget_validation() -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        ContextBudget(max_tokens=0)
    with pytest.raises(ValueError, match="must not be negative"):
        ContextBudget(max_tokens=100, reserve_tokens=-1)
    with pytest.raises(ValueError, match="less than max_tokens"):
        ContextBudget(max_tokens=100, reserve_tokens=100)


def test_reserve_reduces_effective_budget() -> None:
    budget = ContextBudget(max_tokens=1000, reserve_tokens=250)

    assert budget.enabled
    assert budget.effective_tokens == 750
    assert not ContextBudget().enabled


def test_no_compaction_under_budget_or_when_disabled() -> None:
    messages = history("hello", "world")

    under = compact_messages(messages, ContextBudget(max_tokens=10_000))
    disabled = compact_messages(messages, ContextBudget())

    assert under.messages == tuple(messages)
    assert not under.summarized
    assert disabled.messages == tuple(messages)
    assert disabled.tokens_before == disabled.tokens_after


def test_compaction_preserves_system_and_recent_and_summarizes_middle() -> None:
    messages = history(*[f"message number {i} " + "x" * 160 for i in range(8)])
    budget = ContextBudget(max_tokens=200)

    outcome = compact_messages(messages, budget)

    assert outcome.summarized
    assert outcome.compacted_messages >= 1
    assert outcome.messages[0] == msg("system", "prompt")
    assert outcome.messages[1].role == "system"
    assert "summary" in outcome.messages[1].content.lower()
    assert outcome.messages[-1] == messages[-1]
    assert outcome.tokens_after < outcome.tokens_before
    assert outcome.tokens_after <= 200


def test_custom_summarizer_is_used() -> None:
    messages = history(*[f"topic {i} " + "y" * 160 for i in range(6)])

    def summarize(items: Sequence[Message]) -> str:
        return f"covered {len(items)} messages"

    outcome = compact_messages(
        messages, ContextBudget(max_tokens=160), summarizer=summarize
    )

    assert outcome.summarized
    assert "covered" in outcome.messages[1].content


def test_broken_summarizer_falls_back_to_extractive_summary() -> None:
    messages = history(*[f"topic {i} " + "y" * 160 for i in range(6)])

    def broken(_items: Sequence[Message]) -> str:
        raise RuntimeError("summarizer down")

    outcome = compact_messages(
        messages, ContextBudget(max_tokens=160), summarizer=broken
    )

    assert outcome.summarized
    assert "earlier messages" in outcome.messages[1].content


def test_blank_summarizer_output_falls_back() -> None:
    messages = history(*[f"topic {i} " + "y" * 160 for i in range(6)])

    outcome = compact_messages(
        messages, ContextBudget(max_tokens=160), summarizer=lambda _items: "  "
    )

    assert outcome.summarized
    assert "earlier messages" in outcome.messages[1].content


def test_compaction_never_splits_tool_call_from_its_result() -> None:
    # The call's arguments are huge, so a naive suffix cut lands between the
    # tool result and its call. Compaction must grow the suffix backward to
    # keep the pair together (softly exceeding the budget rather than
    # splitting them).
    call = ToolCall(
        id="call-1",
        name="echo",
        arguments='{"text": "' + "t" * 400 + '"}',
    )
    messages = [
        msg("system", "prompt"),
        msg("user", "old request " + "a" * 200),
        msg("assistant", "", tool_calls=(call,)),
        msg("tool", "result " + "b" * 40, name="echo", tool_call_id="call-1"),
        msg("user", "follow up"),
    ]

    outcome = compact_messages(messages, ContextBudget(max_tokens=130))

    assert outcome.summarized
    compacted = list(outcome.messages)
    assert any(m.tool_calls for m in compacted)
    for index, message in enumerate(compacted):
        if message.role == "tool":
            previous = compacted[index - 1]
            assert previous.role == "assistant"
            assert previous.tool_calls
            assert previous.tool_calls[0].id == message.tool_call_id


def test_single_oversized_message_is_preserved() -> None:
    messages = history("x" * 4000)

    outcome = compact_messages(messages, ContextBudget(max_tokens=100))

    assert not outcome.summarized
    assert outcome.messages == tuple(messages)


def test_system_only_history_is_unchanged() -> None:
    messages = [msg("system", "x" * 4000)]

    outcome = compact_messages(messages, ContextBudget(max_tokens=100))

    assert outcome.messages == tuple(messages)


def test_extractive_summary_truncates_long_messages() -> None:
    summary = extractive_summary([msg("user", "word " * 100)])

    assert "Summary of 1 earlier messages" in summary
    assert "…" in summary
