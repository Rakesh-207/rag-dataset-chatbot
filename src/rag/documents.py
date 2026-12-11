"""Dataset rows -> embedding-ready documents.

Each dataset row becomes exactly one document.  No splitting is needed for
FAQ records (they are short), but :func:`chunk_text` is provided for user
uploaded datasets that may contain long free-text answers.
"""

from __future__ import annotations

import pandas as pd

#: Chroma metadata keys stored alongside each embedding.
METADATA_KEYS: tuple[str, ...] = ("id", "category", "question", "answer")


def build_documents(df: pd.DataFrame) -> list[dict]:
    """Convert a cleaned dataset frame into a list of document dicts.

    Each document has:
        ``id``       -> stable string id (chroma requires string ids),
        ``text``     -> ``"[<category>] Q: <question>\\nA: <answer>"``,
        ``metadata`` -> id (int), category, question, answer (all strings/ints).
    """
    documents: list[dict] = []
    for row in df.itertuples(index=False):
        row_id = int(row.id)
        category = str(row.category)
        question = str(row.question)
        answer = str(row.answer)
        documents.append(
            {
                "id": str(row_id),
                "text": f"[{category}] Q: {question}\nA: {answer}",
                "metadata": {
                    "id": row_id,
                    "category": category,
                    "question": question,
                    "answer": answer,
                },
            }
        )
    return documents


def chunk_text(text: str, max_chars: int = 800) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars`` characters.

    Splitting is word- and paragraph-aware: paragraph/line boundaries are
    preferred break points, and over-long single words are hard-sliced.
    No characters are lost — the chunks reproduce the original words.
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}.")
    if not text or not text.strip():
        return []

    chunks: list[str] = []
    for paragraph in text.splitlines():
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        current = ""
        for word in paragraph.split():
            # Hard-slice words longer than max_chars.
            while len(word) > max_chars:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(word[:max_chars])
                word = word[max_chars:]
            candidate = f"{current} {word}".strip()
            if len(candidate) > max_chars and current:
                chunks.append(current)
                current = word
            else:
                current = candidate
        if current:
            _append_chunk(chunks, current, max_chars)
    return chunks


def _append_chunk(chunks: list[str], text: str, max_chars: int) -> None:
    """Append ``text`` to ``chunks``, merging with the previous chunk when it fits."""
    if chunks and len(chunks[-1]) + 1 + len(text) <= max_chars:
        chunks[-1] = f"{chunks[-1]} {text}"
    else:
        chunks.append(text)


def _append_chunk(chunks: list[str], text: str, max_chars: int) -> None:
    """Append ``text`` to ``chunks``, merging with the previous chunk when it fits."""
    if chunks and len(chunks[-1]) + 1 + len(text) <= max_chars:
        chunks[-1] = f"{chunks[-1]} {text}"
    else:
        chunks.append(text)
