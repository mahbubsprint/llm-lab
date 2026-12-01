"""Command-line entry point.

This module decides what to print. Nothing else in the package prints anything -
a library that writes to stdout is impossible to reuse.
"""

from .client import ask
from .cost import format_usage
from .errors import LlmLabError


def main() -> None:
    try:
        answer = ask("Say hello in exactly five words")
    except LlmLabError as exc:
        # Every failure mode arrives here with a message worth reading.
        print(f"Failed: {exc}")
        return

    print(answer.text)
    print(format_usage(answer.usage))
