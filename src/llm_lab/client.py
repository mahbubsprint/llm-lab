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
from .models import Answer, ChatResult, Turn, Usage


def _user_turn(text: str) -> Turn:
    return {"role": "user", "parts": [{"text": text}]}


def _model_turn(text: str) -> Turn:
    return {"role": "model", "parts": [{"text": text}]}


def _build_body(
    contents: list[Turn],
    temperature: float | None,
    system: str | None = None,
) -> dict[str, Any]:
    """Build the request body.

    `temperature is not None` matters: 0.0 is a valid, meaningful temperature
    (deterministic output, which evaluation runs depend on) and it is falsy.
    `if temperature:` would silently drop it.

    A system prompt goes in its own field, not glued onto the user's message.
    The model weights it differently, and it keeps instructions separate from
    untrusted user input.
    """
    # list(contents) snapshots the conversation. Without the copy the body holds
    # a reference to the caller's list, and chat() appending the model's reply
    # afterwards would retroactively change a body that was already sent - which
    # breaks any retry or log that holds on to it.
    body: dict[str, Any] = {"contents": list(contents)}
    if temperature is not None:
        body["generationConfig"] = {"temperature": temperature}
    if system is not None:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return body


def _post(body: dict[str, Any]) -> dict[str, Any]:
    """Send one request and return the decoded JSON, or raise a clear error."""
    try:
        response = httpx.post(
            config.API_URL,
            headers={"x-goog-api-key": config.get_api_key()},
            json=body,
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

    return response.json()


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


def ask(
    prompt: str,
    temperature: float | None = None,
    system: str | None = None,
) -> Answer:
    """Send one prompt with no history. Return the answer and what it cost."""
    body = _build_body([_user_turn(prompt)], temperature, system)
    return _parse(_post(body))


def chat(
    message: str,
    history: list[Turn] | None = None,
    temperature: float | None = None,
    system: str | None = None,
) -> ChatResult:
    """Send a message in the context of a conversation.

    The default is None, not []. A mutable default is created once when the
    function is defined, so every caller would share one list and conversations
    would bleed into each other.

    `list(history)` then copies the caller's list instead of appending to it, so
    their variable is unchanged and the returned history is always a new list.

    The API is stateless: the whole conversation is resent every call, which is
    why input tokens grow on every turn.
    """
    turns: list[Turn] = list(history) if history is not None else []
    turns.append(_user_turn(message))

    answer = _parse(_post(_build_body(turns, temperature, system)))

    turns.append(_model_turn(answer.text))
    return ChatResult(answer=answer, history=turns)


def _error_detail(response: httpx.Response) -> str:
    """Google puts a useful message in the error body. Use it if it is there."""
    try:
        return response.json()["error"]["message"]
    except Exception:
        return response.text[:200]
