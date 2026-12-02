"""Two ways to get an Order out of messy text.

`extract_order_text` asks the model for six lines and parses them. It is the
original approach, kept as the control group for the comparison in the README.

`extract_order_structured` hands the API a JSON schema generated from the Order
model, so the reply cannot have the wrong shape.

The difference between them is the whole point of Lesson 3: one checks after the
fact, the other constrains up front.
"""

from pydantic import ValidationError

from .client import ask
from .errors import OrderParseError
from .models import Answer, Order
from .prompts import EXTRACT_ORDER_JSON, EXTRACT_ORDER_TEXT

FIELDS = ("customer", "items", "total", "currency", "date", "city")


# --- path A: ask for a text format, then parse it --------------------------


def extract_order_text(text: str, temperature: float | None = 0) -> tuple[Order, Answer]:
    """Ask for six lines of `field: value`, then parse them."""
    answer = ask(text, temperature=temperature, system=EXTRACT_ORDER_TEXT)
    return parse_order(answer.text), answer


def parse_order(text: str) -> Order:
    """Parse six `field: value` lines into an Order.

    Only the line-splitting is done here now. Converting "34.97" to a float and
    "2026-11-28" to a date used to be three hand-written functions; they are
    gone, because the Order model does it on construction.
    """
    fields = _split_fields(text)

    missing = [name for name in FIELDS if name not in fields]
    if missing:
        raise OrderParseError(f"Missing field(s): {', '.join(missing)}", text)

    try:
        return Order.model_validate(fields)
    except ValidationError as exc:
        raise OrderParseError(_first_problem(exc), text) from exc


def _split_fields(text: str) -> dict[str, str]:
    """Read `key: value` lines into a dict.

    Strict on purpose. A preamble line, a markdown fence or a stray bullet is a
    failure, not something to skip past - the whole point of the measurement is
    to count how often the model adds one.
    """
    fields: dict[str, str] = {}

    for raw_line in text.strip().splitlines():
        line = raw_line.strip()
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


# --- path B: hand the API a schema and let it constrain the model ----------


def extract_order_structured(
    text: str, temperature: float | None = 0
) -> tuple[Order, Answer]:
    """Constrain the reply to the Order schema, then read it as JSON.

    No line parsing, no field checking, no type conversion. The schema does the
    first two and Pydantic does the third.
    """
    answer = ask(
        text,
        temperature=temperature,
        system=EXTRACT_ORDER_JSON,
        schema=Order.model_json_schema(),
    )
    try:
        return Order.model_validate_json(answer.text), answer
    except ValidationError as exc:
        # Reaching here means the API returned JSON that did not match a schema
        # it was given. Worth knowing about rather than silently retrying.
        raise OrderParseError(_first_problem(exc), answer.text) from exc


def _first_problem(exc: ValidationError) -> str:
    """Turn Pydantic's structured errors into one readable line."""
    first = exc.errors()[0]
    where = ".".join(str(part) for part in first["loc"]) or "<root>"
    return f"{where}: {first['msg']}"
