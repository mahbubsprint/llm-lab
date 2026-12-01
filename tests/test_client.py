"""Tests for the guarantees the code claims but the demo output cannot prove.

None of these call the real API. The HTTP layer is replaced, so they are fast,
free, and they fail for one reason only - the code is wrong.
"""

from typing import Any

import httpx
import pytest

from llm_lab import client, config
from llm_lab.errors import (
    ApiResponseError,
    ApiTimeoutError,
    MissingApiKeyError,
    NetworkError,
    UnexpectedResponseShapeError,
)
from llm_lab.models import Turn

FAKE_PAYLOAD: dict[str, Any] = {
    "candidates": [{"content": {"parts": [{"text": "canned reply"}]}}],
    "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 22},
    "modelVersion": "test-model",
}


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace the network with a recorder.

    Returns a dict that will hold the request body, so a test can assert on what
    would have been sent rather than on what a model happened to reply.
    """
    captured: dict[str, Any] = {}

    def fake_post(body: dict[str, Any]) -> dict[str, Any]:
        captured["body"] = body
        return FAKE_PAYLOAD

    monkeypatch.setattr(client, "_post", fake_post)
    return captured


# --- 1. chat() must not modify the caller's list ---------------------------


def test_chat_does_not_mutate_the_history_you_pass_in(sent: dict[str, Any]) -> None:
    mine: list[Turn] = [{"role": "user", "parts": [{"text": "first"}]}]

    client.chat("second", history=mine)

    assert len(mine) == 1, "chat() appended to the caller's list"
    assert mine[0]["parts"][0]["text"] == "first"


def test_chat_returns_a_different_list(sent: dict[str, Any]) -> None:
    mine: list[Turn] = []

    result = client.chat("hello", history=mine)

    assert result.history is not mine


def test_separate_chats_do_not_share_history(sent: dict[str, Any]) -> None:
    a = client.chat("conversation A")
    b = client.chat("conversation B")

    assert len(a.history) == 2
    assert len(b.history) == 2
    assert "A" not in str(b.history)


def test_chat_sends_the_whole_transcript(sent: dict[str, Any]) -> None:
    first = client.chat("turn one")
    client.chat("turn two", history=first.history)

    # 2 turns of history + the new user message
    assert len(sent["body"]["contents"]) == 3


# --- 2. temperature=0 must reach the request body --------------------------


def test_temperature_zero_is_sent(sent: dict[str, Any]) -> None:
    client.ask("anything", temperature=0)

    assert sent["body"]["generationConfig"]["temperature"] == 0


def test_temperature_none_sends_no_generation_config(sent: dict[str, Any]) -> None:
    client.ask("anything", temperature=None)

    assert "generationConfig" not in sent["body"]


def test_system_prompt_goes_in_its_own_field(sent: dict[str, Any]) -> None:
    client.ask("user text", system="you are a strict extractor")

    assert sent["body"]["systemInstruction"]["parts"][0]["text"] == (
        "you are a strict extractor"
    )
    assert "strict extractor" not in str(sent["body"]["contents"])


# --- 3. every failure mode raises its own clear error ----------------------


def test_missing_key_raises_with_an_actionable_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stop .env from refilling the variable we are about to remove.
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(MissingApiKeyError) as exc:
        config.get_api_key()

    assert ".env" in str(exc.value)


def test_blank_key_is_treated_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("GEMINI_API_KEY", "   ")

    with pytest.raises(MissingApiKeyError):
        config.get_api_key()


def test_non_200_carries_status_and_googles_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "get_api_key", lambda: "fake-key")
    response = httpx.Response(
        429,
        json={"error": {"message": "Quota exceeded for this model"}},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response)

    with pytest.raises(ApiResponseError) as exc:
        client._post({})

    assert exc.value.status_code == 429
    assert "Quota exceeded" in str(exc.value)


def test_timeout_raises_api_timeout_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "get_api_key", lambda: "fake-key")

    def too_slow(*args: Any, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectTimeout("took too long")

    monkeypatch.setattr(httpx, "post", too_slow)

    with pytest.raises(ApiTimeoutError):
        client._post({})


def test_unreachable_host_raises_network_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "get_api_key", lambda: "fake-key")

    def no_route(*args: Any, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("name resolution failed")

    monkeypatch.setattr(httpx, "post", no_route)

    with pytest.raises(NetworkError):
        client._post({})


def test_200_with_the_wrong_shape_raises() -> None:
    # A safety-blocked prompt returns 200 with no candidates at all.
    with pytest.raises(UnexpectedResponseShapeError):
        client._parse({"promptFeedback": {"blockReason": "SAFETY"}})


def test_non_string_reply_text_is_rejected() -> None:
    # The lookup succeeds but gives a number. Before narrowing, this would have
    # been returned as if it were a str.
    with pytest.raises(UnexpectedResponseShapeError):
        client._parse(
            {
                "candidates": [{"content": {"parts": [{"text": 42}]}}],
                "usageMetadata": {},
            }
        )


# --- 4. cost must include thinking tokens ----------------------------------


def test_thinking_tokens_are_counted_as_output() -> None:
    answer = client._parse(
        {
            "candidates": [{"content": {"parts": [{"text": "hi"}]}}],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 95,
            },
            "modelVersion": "test-model",
        }
    )

    # 5 visible + 95 invisible. Counting only the visible ones would
    # understate the cost of this call by 95%.
    assert answer.usage.output_tokens == 100
