"""Data shapes passed between modules.

Two different kinds of shape live here, and the difference matters:

- `TypedDict` for JSON going to or coming from the API. At runtime these are
  plain dicts, so they drop straight into a request body.
- `dataclass` for objects our own code passes around.

In Lesson 3 the dataclasses become Pydantic models, which add validation on top
of the same declarations.
"""

from dataclasses import dataclass
from datetime import date
from typing import Literal, TypedDict

# The only two speakers the API accepts. A plain `str` here would let a typo
# like "assistant" through to the request, where it becomes a 400 you debug at
# runtime instead of an error you see while typing.
Role = Literal["user", "model"]


class Part(TypedDict):
    """One piece of content inside a turn. Text only, for now."""

    text: str


class Turn(TypedDict):
    """One message in a conversation, in the shape the API expects."""

    role: Role
    parts: list[Part]


@dataclass(frozen=True)
class Usage:
    """Token counts for a single call, as reported by the API.

    `output_tokens` includes thinking tokens. They never appear in the response
    text but they are billed at the output rate, so leaving them out would
    silently understate cost.
    """

    input_tokens: int
    output_tokens: int
    model_version: str

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class Answer:
    """What a single call gives back: the text, and what it cost us to get it."""

    text: str
    usage: Usage


@dataclass(frozen=True)
class Order:
    """An order extracted from messy text.

    Every field is optional, because the system prompt tells the model to write
    "unknown" rather than guess. `None` here means "the text did not say" - a
    different thing from an empty string, and the distinction matters to whoever
    consumes this.

    `total` is a float and `date` is a real date. The model returns strings for
    both; converting them here means a caller can do arithmetic and comparisons
    without parsing anything.
    """

    customer: str | None
    items: str | None
    total: float | None
    currency: str | None
    date: date | None
    city: str | None


@dataclass(frozen=True)
class ChatResult:
    """The answer, plus the conversation to pass into the next call.

    `history` is a NEW list every time. It is never the list you passed in, so
    one conversation can never leak into another.
    """

    answer: Answer
    history: list[Turn]
