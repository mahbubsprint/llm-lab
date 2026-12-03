"""Measure whether retrieval actually works.

20 questions, each with the chunk that SHOULD come back. Run them all, count
how often the right chunk is in the top 1, 3 and 5.

Run:  uv run python play/04_eval.py
"""

import json
from pathlib import Path

import httpx

from llm_lab.config import get_api_key

INDEX = Path(__file__).parent / "index.json"
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"

# The golden set. Written by hand, by someone who knows what the right answer is.
# That is the only thing that makes it golden - there is no way to generate this,
# which is exactly why most teams skip it.
#
# (question, source file, expected heading)
CASES = [
    ("why does a long chat get expensive",
     "01-tokens-and-cost.md", "Why conversations get expensive"),
    ("if I set the dial to zero will I get the same reply twice",
     "02-temperature-and-non-determinism.md", "Worked example — the measured result"),
    ("how do I avoid paying to resend the same text on every call",
     "04-context-and-caching.md", "Prompt caching"),
    ("what goes wrong with retrieval",
     "05-rag.md", "Where RAG fails"),
    ("how do I set an environment variable on windows",
     "00-commands-and-resources.md", "Always-on commands"),
    ("how do I quote a customer a monthly price",
     "01-tokens-and-cost.md", "Quoting a client a monthly budget"),
    ("does the model actually remember what I told it earlier",
     "03-next-token-prediction.md", 'Worked example — "what is my favourite colour?"'),
    ("what should a commit message look like",
     "00-commands-and-resources.md", "Commit conventions"),
    ("when should I drop old messages from a conversation",
     "04-context-and-caching.md", "Trimming history: your code decides, not the model"),
    ("what are the options instead of retrieval",
     "05-rag.md", "Alternatives"),
    ("how much does one API call cost",
     "01-tokens-and-cost.md", "Worked example — one call"),
    ("which free providers can I use",
     "00-commands-and-resources.md", "Free LLM providers"),
    ("how can it write a whole function if it only predicts one word",
     "03-next-token-prediction.md", "Longer output — how it writes a whole function"),
    ("what exactly is a token",
     "01-tokens-and-cost.md", "How it actually works"),
    ("what value should I use for extraction tasks",
     "02-temperature-and-non-determinism.md", "How it actually works"),
    ("how do I split documents before embedding them",
     "05-rag.md", "How it works"),
    ("what is going to replace this approach",
     "05-rag.md", "What is coming"),
    ("what do I need for the evaluation phase",
     "00-commands-and-resources.md",
     "Phase 3 — Evaluation (weeks 19–24) · **the differentiator**"),
    ("should I fill up the whole window",
     "04-context-and-caching.md", "The window is a limit, not a budget to spend"),
    ("why can't I use assertEqual to test this",
     "02-temperature-and-non-determinism.md", "The rule to remember"),
]


def embed(text: str) -> list[float]:
    response = httpx.post(
        URL,
        headers={"x-goog-api-key": get_api_key()},
        json={"content": {"parts": [{"text": text}]}},
        timeout=30.0,
    )
    response.raise_for_status()
    values: list[float] = response.json()["embedding"]["values"]
    return values


def similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


rows = json.loads(INDEX.read_text(encoding="utf-8"))
ranks: list[int | None] = []

print(f"{'rank':>5}  {'gap':>6}  question")
print("-" * 78)

for question, source, heading in CASES:
    q = embed(question)
    scored = sorted(
        ((similarity(q, row["embedding"]), row) for row in rows),
        key=lambda pair: pair[0],
        reverse=True,
    )

    # Where did the correct chunk actually land?
    rank = None
    for position, (_, row) in enumerate(scored, start=1):
        if row["source"] == source and row["heading"] == heading:
            rank = position
            break
    ranks.append(rank)

    # The gap between first and second place. A wide gap means the system is
    # confident. A narrow one means it is guessing, even when it guesses right.
    gap = scored[0][0] - scored[1][0]

    mark = "ok " if rank == 1 else f"#{rank}" if rank and rank <= 5 else "MISS"
    print(f"{mark:>5}  {gap:>6.3f}  {question[:62]}")

print("-" * 78)

total = len(CASES)
for k in (1, 3, 5):
    hits = sum(1 for r in ranks if r is not None and r <= k)
    print(f"recall@{k} = {hits}/{total} = {hits / total * 100:.0f}%")
