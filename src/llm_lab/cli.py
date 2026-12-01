"""Command-line entry point.

This module decides what to print. Nothing else in the package prints anything -
a library that writes to stdout is impossible to reuse from, say, a FastAPI
handler later.
"""

from .client import ask, chat
from .cost import estimate_cost_usd, format_usage
from .errors import LlmLabError
from .models import Turn
from .prompts import EXTRACT_ORDER

MESSY_ORDER = (
    "hiya - order 4471 went out to Jane Okafor last friday 28 nov, "
    "2 x blue mug and a teapot, came to 34.97 quid, sending to Leeds"
)


def _texts(history: list[Turn]) -> list[str]:
    """Flatten a history to its message texts, for inspection."""
    return [part["text"] for turn in history for part in turn["parts"]]  # type: ignore[index]


def demo_extract() -> None:
    """The real task: messy text in, structured fields out."""
    print("=== extraction ===")
    print(f"input: {MESSY_ORDER}\n")
    answer = ask(MESSY_ORDER, temperature=0, system=EXTRACT_ORDER)
    print(answer.text)
    print(f"\n{format_usage(answer.usage)}")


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
    except LlmLabError as exc:
        # Every failure mode arrives here with a message worth reading.
        print(f"Failed: {exc}")
