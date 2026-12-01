"""One exception type per failure mode.

Each carries a message a human can act on. A caller can catch `LlmLabError` to
handle everything this package raises, or a specific type to handle one case.
"""


class LlmLabError(Exception):
    """Base for everything this package raises."""


class MissingApiKeyError(LlmLabError):
    """No API key in the environment or .env file."""


class ApiResponseError(LlmLabError):
    """The API answered, but not with 200."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"API returned {status_code}: {detail}")


class UnexpectedResponseShapeError(LlmLabError):
    """A 200 response whose JSON was not the shape we expected.

    Usually means the API changed, or the request was blocked by a safety filter
    and came back without the usual `candidates` block.
    """


class ApiTimeoutError(LlmLabError):
    """The request took longer than the configured timeout."""


class NetworkError(LlmLabError):
    """Could not reach the API at all - DNS, connection refused, offline."""


class OrderParseError(LlmLabError):
    """The model's reply did not match the format the system prompt asked for.

    This is the most common failure in real LLM systems and the reason
    structured output exists. The call succeeded, the model was confident, and
    the text is still unusable.
    """

    def __init__(self, reason: str, raw: str) -> None:
        self.reason = reason
        self.raw = raw
        super().__init__(f"{reason}\n--- model returned ---\n{raw}")
