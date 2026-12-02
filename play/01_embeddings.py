"""What is an embedding?

Run:  uv run python play/01_embeddings.py
"""

import httpx

from llm_lab.config import get_api_key

URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"

SENTENCES = [
    "My parcel has not arrived yet.",
    "Where is my delivery?",
    "I want to return these shoes.",
    "The sea is deep and blue.",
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
    """How close are two directions? 1.0 = same, 0.0 = unrelated."""
    return sum(x * y for x, y in zip(a, b))


vectors = [embed(s) for s in SENTENCES]

print(f"each sentence became {len(vectors[0])} numbers\n")
print("first 5 numbers of sentence 1:", [round(v, 3) for v in vectors[0][:5]], "\n")

for i, a in enumerate(SENTENCES):
    for b, vec in list(zip(SENTENCES, vectors))[i + 1 :]:
        print(f"{similarity(vectors[i], vec):.3f}   {a[:28]:<30} | {b[:28]}")
