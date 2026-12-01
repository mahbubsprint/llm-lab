"""Turn messy order text into a typed Order.

This is hand-written validation, on purpose. Lesson 3 replaces nearly all of it
with a Pydantic model, and the trade is only obvious once you have seen how much
code it takes to do properly - and how many ways the model can still break it.

Everything below exists because the model returns a string and we need an
object. Nothing guarantees that string has the shape the prompt asked for.
"""

import re
from datetime import date, datetime

from .client import ask
from .errors import OrderParseError
from .models import Answer, Order
from .prompts import EXTRACT_ORDER

FIELDS = ("customer", "items", "total", "currency", "date", "city")

# "unknown" is what the system prompt tells the model to write for a missing
# field. Models being models, they also write these.
MISSING = {"unknown", "n/a", "na", "none", "null", "-", ""}

CURRENCY = re.compile(r"^[A-Z]{3}$")


def extract_order(text: str) -> tuple[Order, Answer]:
    """Send messy text to the model and return a typed Order.

    temperature=0 because there is one correct answer here. Variation is pure
    loss on an extraction task.
    """
    answer = ask(text, temperature=0, system=EXTRACT_ORDER)
    return parse_order(answer.text), answer


def parse_order(text: str) -> Order:
    """Parse the model's six lines into an Order, or say exactly what went wrong."""
    fields = _split_fields(text)

    missing = [name for name in FIELDS if name not in fields]
    if missing:
        raise OrderParseError(f"Missing field(s): {', '.join(missing)}", text)

    return Order(
        customer=_clean(fields["customer"]),
        items=_clean(fields["items"]),
        total=_parse_total(fields["total"], text),
        currency=_parse_currency(fields["currency"], text),
        date=_parse_date(fields["date"], text),
        city=_clean(fields["city"]),
    )


def _split_fields(text: str) -> dict[str, str]:
    """Read `key: value` lines into a dict.

    Strict on purpose. A preamble line, a markdown fence or a stray bullet is a
    failure, not something to skip past - the whole point of the measurement is
    to count how often the model adds one.
    """
    fields: dict[str, str] = {}

    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" not in line:
            raise OrderParseError(f"Line is not `field: value`: {line!r}", text)

        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key not in FIELDS:
            raise OrderParseError(f"Unexpected field {key!r}", text)
        if key in fields:
            raise OrderParseError(f"Field {key!r} appeared twice", text)

        fields[key] = value.strip()

    return fields


def _clean(value: str) -> str | None:
    """None means the text did not say. Different from an empty string."""
    return None if value.strip().lower() in MISSING else value.strip()


def _parse_total(value: str, raw: str) -> float | None:
    cleaned = _clean(value)
    if cleaned is None:
        return None

    # The prompt says digits only. The model sends "£34.97" and "34.97 GBP"
    # often enough that stripping is worth it.
    stripped = re.sub(r"[^\d.]", "", cleaned)
    try:
        return float(stripped)
    except ValueError as exc:
        raise OrderParseError(f"total is not a number: {value!r}", raw) from exc


def _parse_currency(value: str, raw: str) -> str | None:
    cleaned = _clean(value)
    if cleaned is None:
        return None

    code = cleaned.upper()
    if not CURRENCY.match(code):
        raise OrderParseError(f"currency is not a 3-letter code: {value!r}", raw)
    return code


def _parse_date(value: str, raw: str) -> date | None:
    cleaned = _clean(value)
    if cleaned is None:
        return None

    try:
        return datetime.strptime(cleaned, "%Y-%m-%d").date()
    except ValueError as exc:
        raise OrderParseError(f"date is not YYYY-MM-DD: {value!r}", raw) from exc
