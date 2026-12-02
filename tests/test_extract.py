"""Tests for parse_order.

Every one of these inputs is a thing a model actually does. The parser is the
only thing standing between that and a crash somewhere further downstream.
"""

from datetime import date

import pytest

from llm_lab.errors import OrderParseError
from llm_lab.extract import parse_order

GOOD = """
customer: Jane Okafor
items: 2 x blue mug and a teapot
total: 34.97
currency: GBP
date: 2026-11-28
city: Leeds
"""


def test_parses_a_well_formed_reply() -> None:
    order = parse_order(GOOD)

    assert order.customer == "Jane Okafor"
    assert order.total == 34.97
    assert order.currency == "GBP"
    assert order.date == date(2026, 11, 28)
    assert order.city == "Leeds"


def test_total_is_a_float_not_a_string() -> None:
    order = parse_order(GOOD)

    # The point of the whole exercise: a caller can do arithmetic without
    # parsing anything.
    assert isinstance(order.total, float)
    assert order.total * 2 == pytest.approx(69.94)


def test_date_is_a_real_date() -> None:
    order = parse_order(GOOD)

    assert isinstance(order.date, date)
    assert order.date.year == 2026


def test_unknown_becomes_none_not_the_string_unknown() -> None:
    order = parse_order(GOOD.replace("date: 2026-11-28", "date: unknown"))

    assert order.date is None


def test_currency_symbol_is_stripped_from_total() -> None:
    order = parse_order(GOOD.replace("total: 34.97", "total: £34.97"))

    assert order.total == 34.97


def test_lowercase_currency_is_normalised() -> None:
    order = parse_order(GOOD.replace("currency: GBP", "currency: gbp"))

    assert order.currency == "GBP"


# --- the ways a model breaks this ------------------------------------------


def test_a_preamble_line_is_a_failure() -> None:
    # "Here are the extracted fields:" - the single most common thing a model
    # adds despite being told not to.
    with pytest.raises(OrderParseError, match="not `field: value`"):
        parse_order("Here are the extracted fields\n" + GOOD)


def test_a_markdown_fence_is_a_failure() -> None:
    with pytest.raises(OrderParseError):
        parse_order("```\n" + GOOD + "\n```")


def test_a_missing_field_is_reported_by_name() -> None:
    without_city = GOOD.replace("city: Leeds", "")

    with pytest.raises(OrderParseError, match="Missing field.*city"):
        parse_order(without_city)


def test_an_invented_field_is_a_failure() -> None:
    with pytest.raises(OrderParseError, match="Unexpected field"):
        parse_order(GOOD + "order_number: 4471\n")


def test_a_repeated_field_is_a_failure() -> None:
    with pytest.raises(OrderParseError, match="twice"):
        parse_order(GOOD + "city: Leeds\n")


def test_a_non_numeric_total_is_a_failure() -> None:
    # Not silently None. "thirty four pounds" is a model that misread the task,
    # and swallowing it would put a null in a financial field.
    with pytest.raises(OrderParseError, match="total"):
        parse_order(GOOD.replace("total: 34.97", "total: thirty four pounds"))


def test_a_nonsense_total_is_a_failure_not_a_none() -> None:
    with pytest.raises(OrderParseError, match="total"):
        parse_order(GOOD.replace("total: 34.97", "total: lots"))


def test_a_negative_total_is_a_failure() -> None:
    # gt=0 in the field declaration, not a hand-written check.
    with pytest.raises(OrderParseError, match="total"):
        parse_order(GOOD.replace("total: 34.97", "total: -5"))


def test_a_currency_name_instead_of_a_code_is_a_failure() -> None:
    with pytest.raises(OrderParseError, match="currency"):
        parse_order(GOOD.replace("currency: GBP", "currency: pounds"))


def test_a_wrongly_formatted_date_is_a_failure() -> None:
    with pytest.raises(OrderParseError, match="date"):
        parse_order(GOOD.replace("date: 2026-11-28", "date: 28 November 2026"))


def test_the_error_carries_what_the_model_actually_said() -> None:
    bad = GOOD.replace("total: 34.97", "total: lots")

    with pytest.raises(OrderParseError) as exc:
        parse_order(bad)

    # Without the raw text in the error, debugging a failure that happens once
    # in twenty runs is guesswork.
    assert "lots" in exc.value.raw
