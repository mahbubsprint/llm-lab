"""One-off experiments that produced the numbers in the README.

Kept because a measurement you cannot re-run is a claim, not a result. Not part
of the normal run - invoke them directly:

    uv run python -c "from llm_lab.experiments import determinism; determinism()"
"""

import time

from . import config
from .client import ask, chat
from .context import history_tokens, sliding_window
from .cost import estimate_cost_usd, format_usage
from .errors import OrderParseError
from .extract import extract_order_structured, extract_order_text
from .models import Turn

MESSY_ORDER = (
    "hiya - order 4471 went out to Jane Okafor last friday 28 nov, "
    "2 x blue mug and a teapot, came to 34.97 quid, sending to Leeds"
)

# The free tier allows 15 requests per minute. Crude, but it lets these finish.
PAUSE_SECONDS = 5


def _texts(history: list[Turn]) -> list[str]:
    return [part["text"] for turn in history for part in turn["parts"]]


def history_isolation() -> None:
    """Two conversations, to show history does not leak between them."""
    a = chat("My favourite colour is green. Remember it.")
    print(f"> {a.answer.text}")
    a = chat("What is my favourite colour?", history=a.history)
    print(f"> {a.answer.text}")

    b = chat("What is my favourite colour?")
    print(f"> {b.answer.text}")

    print(f"A has {len(a.history)} turns, B has {len(b.history)}")
    print(f"'green' leaked into B? {'green' in ' '.join(_texts(b.history)).lower()}")


def determinism(runs: int = 5) -> None:
    """The same prompt, hot and cold. Temperature 0 is not a determinism switch."""
    prompt = "In one short sentence, describe the sea."
    total = 0.0

    for temperature in (1.0, 0.0):
        print(f"\n--- temperature {temperature} x{runs} ---")
        seen: set[str] = set()
        for i in range(1, runs + 1):
            answer = ask(prompt, temperature=temperature)
            seen.add(answer.text.strip())
            total += estimate_cost_usd(answer.usage)
            print(f"{i}. {answer.text.strip()}")
        print(f"--> {len(seen)} distinct out of {runs}")

    print(f"\ncost: ${total:.6f}")


def structured_vs_text(runs: int = 10) -> None:
    """Asking for a text format vs constraining with a JSON schema."""
    for name, extract in (
        ("A: ask for six lines, then parse", extract_order_text),
        ("B: constrain with a JSON schema", extract_order_structured),
    ):
        print(f"\n--- {name} ---")
        failures = 0
        cost = 0.0

        for i in range(1, runs + 1):
            if i > 1:
                time.sleep(PAUSE_SECONDS)
            try:
                order, answer = extract(MESSY_ORDER, 1.0)
                cost += estimate_cost_usd(answer.usage)
                print(f"{i:>3}. ok    total={order.total!r} date={order.date!r}")
            except OrderParseError as exc:
                failures += 1
                print(f"{i:>3}. FAILED - {exc.reason}")
                print("\n".join(f"      | {ln}" for ln in exc.raw.splitlines()))

        rate = failures / runs * 100
        print(f"    {failures}/{runs} failed ({rate:.0f}%) | ${cost / runs:.8f} per call")


def context_growth(turns: int = 40, budget: int = 400) -> None:
    """What a conversation costs with and without a token budget.

    No API calls. The growth is arithmetic - every turn resends the transcript -
    so it can be computed exactly without spending anything.
    """
    exchange = (
        "I have a question about my recent order and the delivery date on it.",
        "Happy to help with that. Could you give me the order number please?",
    )

    history: list[Turn] = []
    unbounded = 0
    bounded = 0

    print(f"budget = {budget} tokens\n")
    print(f"{'turn':>5} {'sent (none)':>13} {'sent (budget)':>15} {'kept':>6}")

    for turn in range(1, turns + 1):
        history.append({"role": "user", "parts": [{"text": exchange[0]}]})
        sent_all = history_tokens(history)
        window = sliding_window(history, budget)
        sent_budget = history_tokens(window)

        unbounded += sent_all
        bounded += sent_budget

        if turn % 5 == 0 or turn == 1:
            print(f"{turn:>5} {sent_all:>13} {sent_budget:>15} {len(window):>6}")

        history.append({"role": "model", "parts": [{"text": exchange[1]}]})

    in_price = config.INPUT_USD_PER_1M / 1_000_000
    print(f"\ntotal input tokens over {turns} turns")
    print(f"  no budget : {unbounded:>8,}   ${unbounded * in_price:.6f}")
    print(f"  budget    : {bounded:>8,}   ${bounded * in_price:.6f}")
    print(f"  saved     : {(1 - bounded / unbounded) * 100:.0f}%")


def usage_line(text: str = MESSY_ORDER) -> None:
    """One extraction, with its cost line."""
    _, answer = extract_order_structured(text)
    print(format_usage(answer.usage))
