"""Retrieval layer: question -> ranked :class:`Source` records."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .documents import METADATA_KEYS
from .embedder import Embedder
from .logging_util import get_logger
from .vector_store import VectorStore

logger = get_logger("rag.retriever")


@dataclass
class Source:
    """One retrieved dataset record (part of the frozen API contract)."""

    id: int
    category: str
    question: str
    answer: str
    similarity: float  # cosine similarity 0..1

    def to_dict(self) -> dict:
        """Serialise the source (handy for Streamlit tables/JSON output)."""
        return asdict(self)


class Retriever:
    """Embeds a question and queries the vector store for top matches."""

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        top_k: int = 5,
        min_similarity: float = 0.30,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(self, question: str, k: int | None = None) -> list[Source]:
        """Return up to ``k`` sources ranked by similarity (descending).

        Blank questions yield an empty list (nothing to embed).  Results are
        *not* filtered by ``min_similarity`` here — the gate is applied
        separately via :meth:`gate_passes` so the UI can always display what
        was retrieved.
        """
        if not question or not question.strip():
            return []
        effective_k = k if k is not None else self.top_k
        embedding = self.embedder.encode([question.strip()])[0]
        metadatas, similarities = self.store.query(embedding, effective_k)
        sources = [
            Source(
                id=int(meta["id"]),
                category=str(meta["category"]),
                question=str(meta["question"]),
                answer=str(meta["answer"]),
                similarity=similarity,
            )
            for meta, similarity in zip(metadatas, similarities)
            if all(key in meta for key in METADATA_KEYS)
        ]
        if not sources:
            # A non-empty query over a populated index should never return
            # nothing; if it does, something is likely wrong (e.g. a wiped or
            # corrupted index) and must not pass as a "normal" refusal.
            logger.warning(
                "Vector store returned 0 sources for a non-empty query "
                "(possible index issue); question=%r",
                question.strip()[:80],
            )
        sources.sort(key=lambda source: source.similarity, reverse=True)
        logger.debug("Retrieved %d source(s) for question: %s", len(sources), question)
        return sources

    def gate_passes(self, sources: list[Source]) -> bool:
        """True when retrieval is confident enough to call the LLM.

        The gate fails when there are no sources at all or the best
        similarity is below ``min_similarity``.
        """
        return bool(sources) and sources[0].similarity >= self.min_similarity
