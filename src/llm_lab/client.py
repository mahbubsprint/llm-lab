"""The only module that touches the network.

Keeping HTTP in one place means the rest of the package can be read, tested and
changed without thinking about requests at all.
"""


from typing import Any

import httpx

from . import config
from .context import sliding_window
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
    schema: dict[str, Any] | None = None,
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

    generation: dict[str, Any] = {}
    if temperature is not None:
        generation["temperature"] = temperature
    if schema is not None:
        # This is the difference between asking and constraining. With a schema
        # the decoder is restricted at each step to tokens that keep the output
        # valid, so a reply missing a required field is not something the model
        # can produce - rather than something we detect afterwards.
        generation["responseMimeType"] = "application/json"
        generation["responseJsonSchema"] = schema
    if generation:
        body["generationConfig"] = generation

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

    # httpx types .json() as Any, because it cannot know what a server sent.
    # Narrow it here, at the boundary, so Any does not leak into the package.
    payload = response.json()
    if not isinstance(payload, dict):
        raise UnexpectedResponseShapeError(
            f"Expected a JSON object, got {type(payload).__name__}"
        )
    return payload


def _parse(payload: dict[str, Any]) -> Answer:
    """Pull the text and token counts out of a 200 response.

    A 200 does not guarantee the shape. A safety-blocked prompt returns 200 with
    no `candidates` at all, so every lookup here is inside the try.
    """
    try:
        raw_text = payload["candidates"][0]["content"]["parts"][0]["text"]
        metadata = payload["usageMetadata"]
    except (KeyError, IndexError, TypeError) as exc:
        raise UnexpectedResponseShapeError(
            f"200 OK, but the response was not the expected shape. "
            f"Top-level keys: {sorted(payload)}"
        ) from exc

    # Everything above came out of an Any, so nothing is guaranteed yet. Check
    # the types we actually depend on before building our own objects from them.
    if not isinstance(raw_text, str):
        raise UnexpectedResponseShapeError(
            f"Expected the reply text to be a string, got {type(raw_text).__name__}"
        )
    if not isinstance(metadata, dict):
        raise UnexpectedResponseShapeError(
            f"Expected usageMetadata to be an object, got {type(metadata).__name__}"
        )

    usage = Usage(
        input_tokens=_count(metadata, "promptTokenCount"),
        # Thinking tokens are billed as output but counted separately.
        output_tokens=(
            _count(metadata, "candidatesTokenCount")
            + _count(metadata, "thoughtsTokenCount")
        ),
        model_version=_text(payload, "modelVersion", default="unknown"),
    )
    return Answer(text=raw_text, usage=usage)


def _count(metadata: dict[str, Any], key: str) -> int:
    """Read a token count, treating anything that is not an int as absent.

    A missing count is 0. A count that arrives as a string or null is a shape we
    do not understand, and guessing a number would quietly corrupt the cost
    figure - so it is also 0, and the total will look obviously wrong.
    """
    value = metadata.get(key, 0)
    return value if isinstance(value, int) else 0


def _text(payload: dict[str, Any], key: str, *, default: str) -> str:
    value = payload.get(key, default)
    return value if isinstance(value, str) else default


def ask(
    prompt: str,
    temperature: float | None = None,
    system: str | None = None,
    schema: dict[str, Any] | None = None,
) -> Answer:
    """Send one prompt with no history. Return the answer and what it cost.

    Pass `schema` (a JSON schema, normally from `SomeModel.model_json_schema()`)
    to constrain the reply to that shape.
    """
    body = _build_body([_user_turn(prompt)], temperature, system, schema)
    return _parse(_post(body))


def chat(
    message: str,
    history: list[Turn] | None = None,
    temperature: float | None = None,
    system: str | None = None,
    budget_tokens: int | None = None,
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

    # What we SEND may be shorter than what we KEEP. The budget trims the
    # request; the returned history is still complete, so the caller decides
    # whether to keep the full record. Trimming the stored history instead
    # would make the forgetting permanent and unrecoverable.
    to_send = sliding_window(turns, budget_tokens) if budget_tokens else turns

    answer = _parse(_post(_build_body(to_send, temperature, system)))

    turns.append(_model_turn(answer.text))
    return ChatResult(answer=answer, history=turns)


def _error_detail(response: httpx.Response) -> str:
    """Google puts a useful message in the error body. Use it if it is there."""
    try:
        message = response.json()["error"]["message"]
    except Exception:
        return response.text[:200]
    return message if isinstance(message, str) else response.text[:200]
