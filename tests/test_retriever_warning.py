"""Focused test: warn (but don't change behavior) when a non-empty query
yields zero sources — an empty result must be visible in ops logs instead of
silently passing as a refusal."""

from __future__ import annotations

import logging

from src.rag.retriever import Retriever


class _EmptyStore:
    """Store stub simulating an empty/corrupted index result."""

    def query(self, embedding, k):  # noqa: ANN001 - test stub
        return [], []


class _FakeEmbedder:
    """Embedder stub: returns a fixed-length vector without any model."""

    def encode(self, texts):  # noqa: ANN001 - test stub
        return [[0.0] * 4 for _ in texts]


def test_empty_retrieval_for_nonempty_query_returns_empty_and_warns(caplog) -> None:
    retriever = Retriever(embedder=_FakeEmbedder(), store=_EmptyStore(), top_k=3, min_similarity=0.30)

    # get_logger sets propagate=False on "rag.retriever", so caplog must
    # attach its handler to that logger directly to capture the record.
    retriever_logger = logging.getLogger("rag.retriever")
    retriever_logger.addHandler(caplog.handler)
    try:
        sources = retriever.retrieve("What is the hostel fee?")
        warnings = [
            record
            for record in caplog.records
            if record.name == "rag.retriever" and record.levelno == logging.WARNING
        ]
    finally:
        retriever_logger.removeHandler(caplog.handler)

    assert sources == []  # behavior unchanged
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "0 sources" in message  # zero-count fact present
    assert "What is the hostel fee?" in message  # truncated question present
