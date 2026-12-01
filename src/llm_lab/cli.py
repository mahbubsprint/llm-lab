"""Command-line entry point.

This module decides what to print. Nothing else in the package prints anything -
a library that writes to stdout is impossible to reuse from, say, a FastAPI
handler later.
"""

import time

from .client import ask, chat
from .cost import estimate_cost_usd, format_usage
from .errors import LlmLabError, OrderParseError
from .extract import extract_order, parse_order
from .models import Turn
from .prompts import EXTRACT_ORDER

MESSY_ORDER = (
    "hiya - order 4471 went out to Jane Okafor last friday 28 nov, "
    "2 x blue mug and a teapot, came to 34.97 quid, sending to Leeds"
)


def _texts(history: list[Turn]) -> list[str]:
    """Flatten a history to its message texts, for inspection."""
    return [part["text"] for turn in history for part in turn["parts"]]


def demo_extract() -> None:
    """The real task: messy text in, a typed object out."""
    print("=== extraction ===")
    print(f"input: {MESSY_ORDER}\n")

    order, answer = extract_order(MESSY_ORDER)

    # These are real types now, not text. total is a float you can add up and
    # date is a date you can compare - no parsing at the call site.
    print(f"customer : {order.customer}")
    print(f"items    : {order.items}")
    print(f"total    : {order.total!r}  ({type(order.total).__name__})")
    print(f"currency : {order.currency}")
    print(f"date     : {order.date!r}  ({type(order.date).__name__})")
    print(f"city     : {order.city}")
    print(f"\n{format_usage(answer.usage)}")


def demo_parse_failures(runs: int = 10) -> None:
    """How often does the model break the parser when it is free to vary?

    temperature=1.0 on a task that has one right answer. This is not how you
    would run extraction - it is how you measure what structure is worth.
    """
    print(f"\n=== parse failures at temperature 1.0, {runs} runs ===")
    failures = 0
    cost = 0.0

    for i in range(1, runs + 1):
        # The free tier allows 15 requests per minute. Sleeping is the crudest
        # possible rate limit and it is here only so this demo can finish;
        # Lesson 7 replaces it with retry and backoff that reacts to the 429
        # instead of guessing.
        if i > 1:
            time.sleep(5)

        answer = ask(MESSY_ORDER, temperature=1.0, system=EXTRACT_ORDER)
        cost += estimate_cost_usd(answer.usage)
        try:
            parse_order(answer.text)
            print(f"{i:>3}. ok")
        except OrderParseError as exc:
            failures += 1
            print(f"{i:>3}. FAILED - {exc.reason}")
            # Print what the model actually said. A failure rate without the
            # raw output tells you something is wrong but never what.
            indented = "\n".join(f"      | {ln}" for ln in exc.raw.splitlines())
            print(indented)

    rate = failures / runs * 100
    print(f"\n{failures}/{runs} failed ({rate:.0f}%) | ${cost:.6f}")


def demo_chat() -> None:
    """Two conversations, to prove history does not leak between them."""
    print("\n=== chat: conversation A ===")
    a = chat("My favourite colour is green. Remember it.")
    print(f"> {a.answer.text}")
    print(format_usage(a.answer.usage))

    a = chat("What is my favourite colour?", history=a.history)
    print(f"> {a.answer.text}")
    print(format_usage(a.answer.usage))

    print("\n=== chat: conversation B (no history passed) ===")
    b = chat("What is my favourite colour?")
    print(f"> {b.answer.text}")
    print(format_usage(b.answer.usage))

    print("\n--- isolation check ---")
    print(f"A has {len(a.history)} turns, B has {len(b.history)}")
    print(f"'green' leaked into B? {'green' in ' '.join(_texts(b.history)).lower()}")


def demo_temperature(runs: int = 5) -> None:
    """The same prompt, five times hot and five times cold.

    This is the point of the whole exercise. Eight years of deterministic
    systems end here.
    """
    prompt = "In one short sentence, describe the sea."
    total = 0.0

    for temperature in (1.0, 0.0):
        print(f"\n=== temperature {temperature} x{runs} ===")
        seen: set[str] = set()
        for i in range(1, runs + 1):
            answer = ask(prompt, temperature=temperature)
            text = answer.text.strip()
            seen.add(text)
            total += estimate_cost_usd(answer.usage)
            print(f"{i}. {text}")
        print(f"--> {len(seen)} distinct answer(s) out of {runs}")

    print(f"\ntotal cost of this experiment: ${total:.6f}")


def main() -> None:
    try:
        demo_extract()
        demo_chat()
        demo_temperature()
        demo_parse_failures()
    except LlmLabError as exc:
        # Every failure mode arrives here with a message worth reading.
        print(f"Failed: {exc}")
