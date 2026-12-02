"""Tests for the context budget."""

from llm_lab.context import (
    estimate_tokens,
    history_tokens,
    sliding_window,
    summarised_window,
)
from llm_lab.models import Turn


def turn(role: str, text: str) -> Turn:
    return {"role": role, "parts": [{"text": text}]}  # type: ignore[typeddict-item]


def conversation(n: int, size: int = 40) -> list[Turn]:
    return [turn("user" if i % 2 == 0 else "model", "x" * size) for i in range(n)]


def test_estimate_is_roughly_four_characters_per_token() -> None:
    assert estimate_tokens("x" * 400) == 100


def test_short_history_is_untouched() -> None:
    history = conversation(4)

    assert sliding_window(history, budget_tokens=10_000) == history


def test_oldest_turns_are_dropped_first() -> None:
    history = [turn("user", "oldest"), turn("model", "middle"), turn("user", "newest")]

    # Each of these is 1 token, so a budget of 2 fits exactly two of them.
    kept = sliding_window(history, budget_tokens=2)

    assert kept[-1] == history[-1]
    assert history[0] not in kept


def test_result_stays_inside_the_budget() -> None:
    kept = sliding_window(conversation(50), budget_tokens=100)

    assert history_tokens(kept) <= 100


def test_the_callers_history_is_not_modified() -> None:
    history = conversation(50)

    sliding_window(history, budget_tokens=20)

    assert len(history) == 50


def test_one_oversized_turn_is_still_sent() -> None:
    # Better to send one too-large turn than an empty conversation. The API
    # will reject it with a clear error; an empty contents list is a confusing
    # 400 that looks like our bug.
    history = [turn("user", "x" * 4000)]

    assert sliding_window(history, budget_tokens=10) == history


def test_cost_stops_growing_once_the_budget_binds() -> None:
    short = sliding_window(conversation(20), budget_tokens=100)
    long = sliding_window(conversation(200), budget_tokens=100)

    # A 10x longer conversation sends the same number of tokens. That is the
    # entire point: cost per turn becomes flat instead of linear.
    assert history_tokens(short) == history_tokens(long)


def test_summarised_window_prepends_a_note_when_turns_are_dropped() -> None:
    result = summarised_window(
        conversation(50), budget_tokens=100, summarise=lambda _: "they discussed mugs"
    )

    assert "they discussed mugs" in str(result[0])
    assert result[0]["role"] == "user"


def test_summarised_window_adds_nothing_when_everything_fits() -> None:
    history = conversation(4)

    result = summarised_window(
        history, budget_tokens=10_000, summarise=lambda _: "should not be called"
    )

    assert result == history
