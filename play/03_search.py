"""Search the index. Question in, nearest chunks out. No LLM yet.

Run:  uv run python play/03_search.py "why is output more expensive than input"
"""

import json
import sys
from pathlib import Path

import httpx

from llm_lab.config import get_api_key

INDEX = Path(__file__).parent / "index.json"
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"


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


question = " ".join(sys.argv[1:]) or "why does a long chat get expensive"
rows = json.loads(INDEX.read_text(encoding="utf-8"))

# This is the SQL `ORDER BY embedding <=> :q LIMIT 3`, written out by hand.
# Score every row, sort, keep the top few. Postgres does exactly this, just
# faster and with an index once there are millions of rows.
q = embed(question)
scored = sorted(
    ((similarity(q, row["embedding"]), row) for row in rows),
    key=lambda pair: pair[0],
    reverse=True,
)

print(f'question: "{question}"')
print(f"compared against {len(rows)} chunks\n")

print("TOP 3 - these would go in the prompt")
for score, row in scored[:3]:
    print(f"  {score:.3f}  {row['source']:<38} {row['heading']}")

print("\nNEXT 3 - these would not")
for score, row in scored[3:6]:
    print(f"  {score:.3f}  {row['source']:<38} {row['heading']}")

print("\nWORST - furthest from the question")
for score, row in scored[-2:]:
    print(f"  {score:.3f}  {row['source']:<38} {row['heading']}")
