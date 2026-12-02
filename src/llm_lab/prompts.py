"""System prompts.

Kept out of client.py so prompts can be read, diffed and changed without
touching networking code. In Phase 3 these get version numbers, because a
changed prompt invalidates every evaluation score measured against the old one.

Every prompt is built with textwrap.dedent. A triple-quoted string indented
inside a module keeps its leading spaces, and those spaces are sent to the
model - wasted tokens, and measurably worse output on some models.
"""

import textwrap

EXTRACT_ORDER_TEXT = textwrap.dedent(
    """
    You extract order details from messy customer text.

    Return exactly these six fields, one per line, in this order:
    customer, items, total, currency, date, city

    Format each line as:  field: value

    Rules:
    - If a field is not in the text, write "unknown". Never guess.
    - total is digits only, no currency symbol.
    - currency is a three-letter code (GBP, USD, EUR).
    - date is YYYY-MM-DD.
    - Output nothing except the six lines. No preamble, no explanation.
    """
).strip()


# The same task, minus every instruction about format. The schema carries all of
# that now. Google's docs are explicit that repeating a schema in the prompt
# makes output worse, and it is wasted input tokens on every call.
EXTRACT_ORDER_JSON = textwrap.dedent(
    """
    You extract order details from messy customer text.

    Use null for any field the text does not mention. Never guess.
    """
).strip()
