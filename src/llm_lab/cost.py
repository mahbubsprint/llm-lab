"""Turn token counts into money.

Prices are quoted per 1,000,000 tokens, so every calculation divides by a million.
"""

from . import config
from .models import Usage

TOKENS_PER_PRICE_UNIT = 1_000_000


def estimate_cost_usd(usage: Usage) -> float:
    """What this call would have cost on the paid tier.

    On the free tier you are charged nothing. This is the number you would pay
    at published rates, which is what a client budget is built from.
    """
    input_cost = usage.input_tokens / TOKENS_PER_PRICE_UNIT * config.INPUT_USD_PER_1M
    output_cost = usage.output_tokens / TOKENS_PER_PRICE_UNIT * config.OUTPUT_USD_PER_1M
    return input_cost + output_cost


def format_usage(usage: Usage) -> str:
    """One line of usage and cost, for printing after a call."""
    cost = estimate_cost_usd(usage)
    return (
        f"[{usage.model_version}] "
        f"in={usage.input_tokens} out={usage.output_tokens} "
        f"total={usage.total_tokens} tokens | "
        f"${cost:.8f} (${cost * 1000:.4f} per 1,000 calls)"
    )
