"""ChromaDB vector store with a cosine-similarity space.

Distance/similarity convention (verified against chromadb 1.5.9):
Chroma returns ``distance`` values computed with the configured HNSW space.
For ``hnsw space = "cosine"`` the stored distance is ``1 - cosine_similarity``
(identical vectors -> distance 0.0, orthogonal vectors -> distance 1.0).
:meth:`VectorStore.query` therefore converts every hit with::

    similarity = 1 - distance

and clamps the result to ``[0.0, 1.0]`` to absorb tiny floating point noise.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
import numpy as np
from chromadb.errors import NotFoundError

from .logging_util import get_logger

logger = get_logger("rag.vector_store")

#: Number of documents upserted per batch (keeps large uploads responsive).
_UPSERT_BATCH_SIZE = 128


class VectorStore:
    """Persistent ChromaDB collection storing FAQ documents + embeddings."""

    def __init__(self, persist_dir: str | Path, collection_name: str) -> None:
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection: chromadb.Collection | None = None
        logger.info("Vector store ready at '%s' (collection '%s')", persist_dir, collection_name)

    def _get_collection(self, *, refresh: bool = False) -> chromadb.Collection:
        """Get or create the collection, forcing a cosine HNSW space.

        Prefers the chromadb >= 1.x ``configuration`` argument and falls back
        to the legacy ``metadata={"hnsw:space": "cosine"}`` form for older
        versions.  Both configure the same index; cosine distance is required
        for the ``similarity = 1 - distance`` conversion in :meth:`query`.

        ``refresh=True`` re-resolves the handle by name after another
        pipeline instance deleted and rebuilt the collection (the cached
        handle would otherwise point at a stale collection id).
        """
        if refresh or self._collection is None:
            try:
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    configuration={"hnsw": {"space": "cosine"}},
                )
            except TypeError:  # chromadb < 1.0 has no `configuration` kwarg
                self._collection = self._client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
        return self._collection

    def build(self, docs: list[dict], embeddings: np.ndarray) -> None:
        """(Re)build the collection from ``docs`` and their ``embeddings``.

        The existing collection (if any) is deleted first so a rebuild always
        reflects the current dataset exactly — no stale vectors survive.
        """
        if len(docs) != len(embeddings):
            raise ValueError(
                f"docs/embeddings length mismatch: {len(docs)} docs vs {len(embeddings)} vectors."
            )
        if not docs:
            raise ValueError("Cannot build an index from an empty document list.")

        try:
            self._client.delete_collection(self.collection_name)
        except Exception:  # collection simply did not exist yet
            pass
        self._collection = None
        collection = self._get_collection()

        for start in range(0, len(docs), _UPSERT_BATCH_SIZE):
            batch = docs[start : start + _UPSERT_BATCH_SIZE]
            collection.upsert(
                ids=[doc["id"] for doc in batch],
                documents=[doc["text"] for doc in batch],
                metadatas=[doc["metadata"] for doc in batch],
                embeddings=embeddings[start : start + _UPSERT_BATCH_SIZE].tolist(),
            )
        logger.info(
            "Indexed %d document(s) into '%s' (persisted at %s)",
            len(docs),
            self.collection_name,
            self.persist_dir,
        )

    def query(self, embedding: np.ndarray, k: int) -> tuple[list[dict], list[float]]:
        """Return ``(metadatas, similarities)`` for the ``k`` nearest neighbours.

        ``k`` is clamped to the collection size; an empty collection returns
        two empty lists.  Similarities are cosine similarities in ``[0, 1]``.
        A stale handle (collection rebuilt by another pipeline instance) is
        re-resolved transparently.
        """
        try:
            collection = self._get_collection()
            count = collection.count()
        except NotFoundError:  # handle points at a deleted collection
            collection = self._get_collection(refresh=True)
            count = collection.count()
        if count == 0:
            return [], []
        k = max(1, min(int(k), count))
        result = collection.query(
            query_embeddings=[np.asarray(embedding, dtype=float).tolist()],
            n_results=k,
            include=["metadatas", "distances"],
        )
        metadatas = [dict(meta) for meta in result["metadatas"][0]]
        similarities = [
            max(0.0, min(1.0, 1.0 - float(distance))) for distance in result["distances"][0]
        ]
        return metadatas, similarities

    def count(self) -> int:
        """Number of vectors currently stored in the collection."""
        try:
            return int(self._get_collection().count())
        except NotFoundError:  # collection was deleted; recreate empty
            return int(self._get_collection(refresh=True).count())
