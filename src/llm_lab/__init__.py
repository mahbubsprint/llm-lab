"""llm-lab - a raw-HTTP client for the Gemini API.

Public surface. Importers should use these names rather than reaching into
submodules, so internals can move without breaking callers.
"""

from .client import ask, chat
from .cost import estimate_cost_usd, format_usage
from .errors import (
    ApiResponseError,
    ApiTimeoutError,
    LlmLabError,
    MissingApiKeyError,
    NetworkError,
    UnexpectedResponseShapeError,
)
from .models import Answer, ChatResult, Turn, Usage

__all__ = [
    "ask",
    "chat",
    "Answer",
    "ChatResult",
    "Turn",
    "Usage",
    "estimate_cost_usd",
    "format_usage",
    "LlmLabError",
    "MissingApiKeyError",
    "ApiResponseError",
    "UnexpectedResponseShapeError",
    "ApiTimeoutError",
    "NetworkError",
]
