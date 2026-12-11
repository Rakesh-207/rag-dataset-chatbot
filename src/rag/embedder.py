"""Sentence embedding wrapper around ``SentenceTransformer``.

Embeddings are L2-normalised so cosine similarity reduces to a dot product,
which is also what the ChromaDB collection uses (``hnsw space = cosine``).
Model instances are cached per model name so repeated pipeline construction
(e.g. Streamlit reruns) loads the model only once per process.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from .logging_util import get_logger

logger = get_logger("rag.embedder")

#: Process-level cache: model name -> loaded Embedder.
_CACHE: dict[str, "Embedder"] = {}


class Embedder:
    """Thin, cached wrapper producing normalised sentence embeddings."""

    def __init__(self, model_name: str) -> None:
        logger.info("Loading embedding model '%s' (first load may download it)", model_name)
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    @property
    def dim(self) -> int:
        """Embedding dimensionality of the loaded model."""
        # sentence-transformers >= 6 renamed the getter; support both names.
        getter = getattr(self._model, "get_embedding_dimension", None)
        if getter is None:
            getter = self._model.get_sentence_embedding_dimension
        return int(getter())

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode ``texts`` into an ``(n, dim)`` float array with unit norm.

        An empty input returns an empty ``(0, dim)`` array instead of
        hitting the model.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    @classmethod
    def cached(cls, model_name: str) -> "Embedder":
        """Return the process-wide shared instance for ``model_name``."""
        if model_name not in _CACHE:
            _CACHE[model_name] = cls(model_name)
        return _CACHE[model_name]


def get_embedder(model_name: str) -> Embedder:
    """Convenience accessor for :meth:`Embedder.cached`."""
    return Embedder.cached(model_name)
