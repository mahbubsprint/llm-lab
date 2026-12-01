"""Settings and constants.

Nothing in this module touches the network. It only answers "what should we call,
and what does it cost?"
"""

import os

from dotenv import load_dotenv

from .errors import MissingApiKeyError

MODEL = "gemini-3.5-flash-lite"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

REQUEST_TIMEOUT_SECONDS = 30.0

# Paid-tier price in USD per 1,000,000 tokens.
# Checked 2026-12-01 against third-party pricing trackers, NOT Google's own page.
# TODO: confirm at https://ai.google.dev/gemini-api/docs/pricing
INPUT_USD_PER_1M = 0.30
OUTPUT_USD_PER_1M = 2.50


def get_api_key() -> str:
    """Return the API key, or explain clearly why we cannot.

    Called at request time, never at import time: a module that reads config when
    it is first imported crashes before any error handling exists.
    """
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")

    # `is None` and `== ""` are different failures, but the fix is the same, so
    # they share a message. Note this is NOT `if not key` — see the falsy trap.
    if key is None or key.strip() == "":
        raise MissingApiKeyError(
            "GEMINI_API_KEY is not set.\n"
            "Add it to llm-lab/.env as:  GEMINI_API_KEY=your-key\n"
            "Get a key at https://aistudio.google.com/apikey"
        )
    return key
