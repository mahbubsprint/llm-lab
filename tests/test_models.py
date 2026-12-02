"""Tests for the Order model itself - validation, coercion and the schema.

These cover what Pydantic now does in place of the hand-written converters that
used to live in extract.py.
"""

import datetime

import pytest
from pydantic import ValidationError

from llm_lab.models import Order


def test_strings_are_converted_to_real_types() -> None:
    order = Order.model_validate(
        {"total": "34.97", "date": "2026-11-28", "customer": "Jane"}
    )

    assert order.total == 34.97
    assert isinstance(order.total, float)
    assert order.date == datetime.date(2026, 11, 28)


def test_unknown_and_friends_become_none() -> None:
    for filler in ("unknown", "Unknown", "n/a", "none", "-", ""):
        order = Order.model_validate({"city": filler})
        assert order.city is None, f"{filler!r} should mean missing"


def test_currency_is_uppercased_then_checked() -> None:
    assert Order.model_validate({"currency": "gbp"}).currency == "GBP"


def test_currency_must_be_three_letters() -> None:
    with pytest.raises(ValidationError):
        Order.model_validate({"currency": "pounds"})


def test_total_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        Order.model_validate({"total": -1})


def test_currency_symbols_are_stripped() -> None:
    assert Order.model_validate({"total": "£34.97"}).total == 34.97
    assert Order.model_validate({"total": "34.97 GBP"}).total == 34.97


def test_nonsense_total_raises_rather_than_becoming_none() -> None:
    # The regression that stripping symbols introduced: "lots" strips to "",
    # which would read as a missing value and put a null in a money field.
    with pytest.raises(ValidationError):
        Order.model_validate({"total": "lots"})


def test_reads_json_directly() -> None:
    order = Order.model_validate_json(
        '{"customer": "Jane", "total": 34.97, "date": "2026-11-28"}'
    )

    assert order.customer == "Jane"
    assert order.date == datetime.date(2026, 11, 28)


def test_every_field_is_optional() -> None:
    order = Order.model_validate({})

    assert order.customer is None
    assert order.total is None


# --- the schema handed to the model ----------------------------------------


def test_schema_lists_every_field() -> None:
    schema = Order.model_json_schema()

    assert set(schema["properties"]) == {
        "customer",
        "items",
        "total",
        "currency",
        "date",
        "city",
    }


def test_schema_carries_the_constraints() -> None:
    # The constraint and its documentation cannot drift apart, because the
    # model declaration is the source of both.
    currency = Order.model_json_schema()["properties"]["currency"]
    assert any("pattern" in option for option in currency["anyOf"])


def test_schema_marks_date_as_a_date() -> None:
    date_field = Order.model_json_schema()["properties"]["date"]
    assert any(option.get("format") == "date" for option in date_field["anyOf"])
