"""Tests for :mod:`src.rag.documents` — document building and chunking."""

from __future__ import annotations

import pandas as pd
import pytest

from src.rag.documents import build_documents, chunk_text


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [7, 12],
            "category": ["Admissions", "Hostel"],
            "question": ["How to apply?", "What is the hostel fee?"],
            "answer": ["Use the portal.", "85000 rupees per year for AC."],
        }
    )


class TestBuildDocuments:
    def test_text_format_includes_category_prefix(self) -> None:
        docs = build_documents(_frame())
        assert docs[0]["text"] == "[Admissions] Q: How to apply?\nA: Use the portal."

    def test_ids_are_strings_for_chroma(self) -> None:
        docs = build_documents(_frame())
        assert docs[0]["id"] == "7"
        assert docs[1]["id"] == "12"

    def test_metadata_carries_row_fields(self) -> None:
        docs = build_documents(_frame())
        assert docs[1]["metadata"] == {
            "id": 12,
            "category": "Hostel",
            "question": "What is the hostel fee?",
            "answer": "85000 rupees per year for AC.",
        }

    def test_one_document_per_row_in_order(self) -> None:
        docs = build_documents(_frame())
        assert len(docs) == 2
        assert docs[0]["metadata"]["id"] == 7

    def test_empty_frame_gives_empty_list(self) -> None:
        empty = pd.DataFrame({"id": [], "category": [], "question": [], "answer": []})
        assert build_documents(empty) == []


class TestChunkText:
    def test_short_text_single_chunk(self) -> None:
        assert chunk_text("hello world", max_chars=50) == ["hello world"]

    def test_empty_text_returns_empty_list(self) -> None:
        assert chunk_text("") == []
        assert chunk_text("   \n  ") == []

    def test_chunks_respect_max_chars(self) -> None:
        text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(5))
        chunks = chunk_text(text, max_chars=120)
        assert len(chunks) > 1
        assert all(len(chunk) <= 120 for chunk in chunks)
        # No words lost or duplicated: every word appears in the chunks.
        assert all(word in " ".join(chunks) for word in text.split())

    def test_single_long_word_hard_split(self) -> None:
        word = "x" * 250
        chunks = chunk_text(word, max_chars=100)
        assert all(len(chunk) <= 100 for chunk in chunks)
        assert "".join(chunks) == word

    def test_invalid_max_chars_raises(self) -> None:
        with pytest.raises(ValueError, match="max_chars must be positive"):
            chunk_text("abc", max_chars=0)
