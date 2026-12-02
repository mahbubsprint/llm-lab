"""Data shapes passed between modules.

Two different kinds of shape live here, and the difference matters:

- `TypedDict` for JSON going to or coming from the API. At runtime these are
  plain dicts, so they drop straight into a request body.
- `dataclass` for objects our own code passes around.

In Lesson 3 the dataclasses become Pydantic models, which add validation on top
of the same declarations.
"""

import datetime
import re
from dataclasses import dataclass
from typing import Literal, TypedDict

from pydantic import BaseModel, Field, field_validator

# What a model writes when a field is not in the source text. The system prompt
# asks for "unknown"; these are the others it reaches for anyway.
MISSING = {"unknown", "n/a", "na", "none", "null", "-", ""}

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


class Order(BaseModel):
    """An order extracted from messy text.

    A BaseModel rather than a dataclass, for three things a dataclass cannot do:

    1. It validates on construction. `Order(total="34.97")` converts to a float;
       `Order(total="lots")` raises a ValidationError naming the field.
    2. It reads JSON directly with `model_validate_json`.
    3. It emits a JSON schema, which is handed to the API so the model is
       *constrained* to this shape instead of merely asked for it.

    Every field is optional because a source text may genuinely not mention one.
    `None` means "the text did not say", which is different from an empty string.

    The constraints below are not decoration. They end up in the schema the model
    receives, so the rule and the documentation of the rule cannot drift apart.
    """

    customer: str | None = None
    items: str | None = None
    total: float | None = Field(default=None, gt=0)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    # `datetime.date`, not a bare `date`, because the field is also called date.
    # In a class body Python binds the value before it evaluates the annotation,
    # so `date: date | None = None` makes `date` None and then tries None | None.
    date: datetime.date | None = None
    city: str | None = None

    @field_validator("*", mode="before")
    @classmethod
    def blank_and_unknown_mean_none(cls, value: object) -> object:
        """Treat the model's filler words as a missing value.

        The system prompt asks for "unknown" when a field is absent. Models also
        write "n/a", "none" and "-". All of them mean the same thing, and none of
        them should reach a caller as a string.
        """
        if isinstance(value, str) and value.strip().lower() in MISSING:
            return None
        return value

    @field_validator("currency", mode="before")
    @classmethod
    def uppercase_currency(cls, value: object) -> object:
        """"gbp" is a correct answer written badly. Normalise before validating."""
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("total", mode="before")
    @classmethod
    def strip_currency_symbols(cls, value: object) -> object:
        """Accept "£34.97" and "34.97 GBP" as the number 34.97.

        The prompt says digits only. The model sends symbols often enough that
        rejecting them would fail calls that got the answer right.
        """
        if not isinstance(value, str):
            return value

        stripped = re.sub(r"[^\d.\-]", "", value)
        # If stripping left nothing, the input was not a number wearing a
        # symbol - it was "lots" or "thirty four pounds". Hand back the
        # original so validation fails loudly. Returning "" here would be read
        # as a missing value and the bad total would silently become None.
        return stripped if stripped.strip(".-") else value


@dataclass(frozen=True)
class ChatResult:
    """The answer, plus the conversation to pass into the next call.

    `history` is a NEW list every time. It is never the list you passed in, so
    one conversation can never leak into another.
    """

    answer: Answer
    history: list[Turn]
