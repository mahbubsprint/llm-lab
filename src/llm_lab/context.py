"""Keeping a conversation inside a token budget.

The model has no memory, so every call resends the whole transcript. The
transcript grows, the cost grows with roughly the square of the turn count, and
eventually the request exceeds the context window and simply fails.

Something has to be dropped. This module is about choosing what.

Two policies, both measurable:

- `sliding_window` keeps the most recent turns and forgets the rest.
- `summarised_window` keeps the recent turns and replaces the dropped ones with
  a short summary, so old facts survive in compressed form.

Neither is correct in general. Which one you want depends on whether your
conversations refer back to things said early on, and that is an empirical
question about your traffic - not a preference.
"""

from collections.abc import Callable

from .models import Turn

# A token is roughly four characters of English. This is an estimate and it is
# wrong by a few percent, which is fine for a budget - you are deciding how much
# to drop, not billing anyone. Exact counts come back in usageMetadata after the
# call, and the API has a countTokens endpoint when you need them beforehand.
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def turn_tokens(turn: Turn) -> int:
    return sum(estimate_tokens(part["text"]) for part in turn["parts"])


def history_tokens(history: list[Turn]) -> int:
    return sum(turn_tokens(turn) for turn in history)


def sliding_window(history: list[Turn], budget_tokens: int) -> list[Turn]:
    """Keep the most recent turns that fit in the budget. Forget the rest.

    Walks backwards from the newest turn, because recent context is almost
    always more relevant than old context. Returns a new list - the caller's
    history is never modified.

    A single turn larger than the whole budget is still returned, because
    sending one oversized turn is better than sending an empty conversation.
    """
    kept: list[Turn] = []
    used = 0

    for turn in reversed(history):
        cost = turn_tokens(turn)
        if used + cost > budget_tokens and kept:
            break
        kept.append(turn)
        used += cost

    kept.reverse()
    return kept


def summarised_window(
    history: list[Turn],
    budget_tokens: int,
    summarise: Callable[[str], str],
) -> list[Turn]:
    """Keep recent turns, and compress the dropped ones into a single note.

    The note is injected as a user turn, because the API only accepts "user" and
    "model" roles inside contents - there is nowhere else to put it.

    Costs one extra model call whenever turns are dropped. Worth it when
    conversations refer back to things said early on, wasteful when they do not.
    """
    kept = sliding_window(history, budget_tokens)
    if len(kept) == len(history):
        return kept

    dropped = history[: len(history) - len(kept)]
    transcript = "\n".join(
        f"{turn['role']}: {part['text']}" for turn in dropped for part in turn["parts"]
    )

    note: Turn = {
        "role": "user",
        "parts": [{"text": f"[Earlier in this conversation: {summarise(transcript)}]"}],
    }
    return [note, *kept]
