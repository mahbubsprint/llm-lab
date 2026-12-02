"""Build the search index: chop your notes into chunks, embed each one, save.

Run:  uv run python play/02_build_index.py

Writes play/index.json. Re-run it whenever the notes change.
"""

import json
from pathlib import Path

import httpx

from llm_lab.config import get_api_key

NOTES = Path(__file__).resolve().parents[2] / "notes"
INDEX = Path(__file__).parent / "index.json"
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"


def chunk_by_heading(text: str) -> list[str]:
    """Split a markdown file at its ## headings.

    Splitting on the document's own structure, not on a character count. A
    heading marks where one idea ends and the next begins, which is the
    boundary you want: one chunk, one idea.
    """
    chunks: list[str] = []
    current: list[str] = []

    for line in text.splitlines():
        if line.startswith("## ") and current:
            chunks.append("\n".join(current).strip())
            current = []
        current.append(line)

    if current:
        chunks.append("\n".join(current).strip())

    return [c for c in chunks if c.strip()]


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


rows = []

for path in sorted(NOTES.glob("*.md")):
    chunks = chunk_by_heading(path.read_text(encoding="utf-8"))
    print(f"{path.name:<38} {len(chunks):>3} chunks")

    for chunk in chunks:
        heading = chunk.splitlines()[0].lstrip("# ").strip()
        rows.append(
            {
                "source": path.name,
                "heading": heading,
                "text": chunk,
                "embedding": embed(chunk),
            }
        )

INDEX.write_text(json.dumps(rows), encoding="utf-8")

print(f"\n{len(rows)} chunks embedded")
print(f"each embedding has {len(rows[0]['embedding'])} numbers")
print(f"index.json is {INDEX.stat().st_size / 1_000_000:.1f} MB")
