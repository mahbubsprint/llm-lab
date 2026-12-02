"""Command-line entry point.

One job: extract an order from messy text.

    uv run llm-lab
    uv run llm-lab "order 92 for Sam, one kettle, 19.99, Bristol, 2026-12-01"

This module decides what to print. Nothing else in the package prints anything -
a library that writes to stdout cannot be reused from a FastAPI handler later.
"""

import sys

from .cost import format_usage
from .errors import LlmLabError
from .experiments import MESSY_ORDER
from .extract import extract_order_structured
from .models import Order


def _show(order: Order) -> None:
    print(f"customer : {order.customer}")
    print(f"items    : {order.items}")
    print(f"total    : {order.total}")
    print(f"currency : {order.currency}")
    print(f"date     : {order.date}")
    print(f"city     : {order.city}")


def main() -> None:
    text = " ".join(sys.argv[1:]) or MESSY_ORDER

    try:
        order, answer = extract_order_structured(text)
    except LlmLabError as exc:
        print(f"Failed: {exc}")
        sys.exit(1)

    _show(order)
    print(f"\n{format_usage(answer.usage)}")
