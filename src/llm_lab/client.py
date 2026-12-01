"""The only module that touches the network.

Keeping HTTP in one place means the rest of the package can be read, tested and
changed without thinking about requests at all.
"""

from typing import Any

import httpx

from . import config
from .errors import (
    ApiResponseError,
    ApiTimeoutError,
    NetworkError,
    UnexpectedResponseShapeError,
)
from .models import Answer, Usage


def _build_body(prompt: str, temperature: float | None) -> dict[str, Any]:
    """Build the request body.

    `temperature is not None` matters: 0.0 is a valid, meaningful temperature
    (deterministic output, which evaluation runs depend on) and it is falsy.
    `if temperature:` would silently drop it.
    """
    body: dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}
    if temperature is not None:
        body["generationConfig"] = {"temperature": temperature}
    return body


def _parse(payload: dict[str, Any]) -> Answer:
    """Pull the text and token counts out of a 200 response.

    A 200 does not guarantee the shape. A safety-blocked prompt returns 200 with
    no `candidates` at all, so every lookup here is inside the try.
    """
    try:
        text = payload["candidates"][0]["content"]["parts"][0]["text"]
        metadata = payload["usageMetadata"]
    except (KeyError, IndexError, TypeError) as exc:
        raise UnexpectedResponseShapeError(
            f"200 OK, but the response was not the expected shape. "
            f"Top-level keys: {sorted(payload)}"
        ) from exc

    usage = Usage(
        input_tokens=metadata.get("promptTokenCount", 0),
        # Thinking tokens are billed as output but counted separately.
        output_tokens=(
            metadata.get("candidatesTokenCount", 0)
            + metadata.get("thoughtsTokenCount", 0)
        ),
        model_version=payload.get("modelVersion", "unknown"),
    )
    return Answer(text=text, usage=usage)


def ask(prompt: str, temperature: float | None = None) -> Answer:
    """Send one prompt, return the answer and what it cost.

    Raises a specific LlmLabError subclass for each way this can fail.
    """
    try:
        response = httpx.post(
            config.API_URL,
            headers={"x-goog-api-key": config.get_api_key()},
            json=_build_body(prompt, temperature),
            timeout=config.REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as exc:
        raise ApiTimeoutError(
            f"No response within {config.REQUEST_TIMEOUT_SECONDS}s. "
            f"The model may be slow, or the network is down."
        ) from exc
    except httpx.RequestError as exc:
        raise NetworkError(f"Could not reach the API: {exc}") from exc

    if response.status_code != 200:
        raise ApiResponseError(response.status_code, _error_detail(response))

    return _parse(response.json())


def _error_detail(response: httpx.Response) -> str:
    """Google puts a useful message in the error body. Use it if it is there."""
    try:
        return response.json()["error"]["message"]
    except Exception:
        return response.text[:200]
