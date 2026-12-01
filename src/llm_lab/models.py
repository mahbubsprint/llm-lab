"""Data shapes passed between modules.

Plain dataclasses for now. In Lesson 3 these become Pydantic models, which add
validation on top of the same idea.
"""

from dataclasses import dataclass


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
