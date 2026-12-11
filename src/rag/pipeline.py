"""End-to-end RAG pipeline: load data -> embed -> index -> retrieve -> answer.

This module owns the frozen API contract with the Streamlit UI::

    pipeline = RAGPipeline(RAGConfig(...))
    sources  = pipeline.retrieve(question, k=None)   # list[Source]
    result   = pipeline.answer(question)             # RAGAnswer

Grounding behaviour:
* meta/scope questions (greetings, "What is this dataset about?", ...) are
  answered deterministically from the dataset itself with ``meta=True`` —
  no LLM call (see :mod:`src.rag.meta`);
* if retrieval finds nothing, or the best similarity is below
  ``config.min_similarity``, the LLM is NOT called and the answer is exactly
  ``REFUSAL_MESSAGE`` with ``refusal=True, grounded=False``;
* otherwise the generator produces an answer from the retrieved context and a
  post-generation check flags any "could not find"-style reply as a refusal.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd

from .config import RAGConfig, load_env
from .data_loader import load_dataset
from .documents import build_documents
from .embedder import Embedder
from .generator import Generator, REFUSAL_MESSAGE, is_refusal
from .llm import get_llm
from .logging_util import get_logger
from .meta import build_meta_answer, meta_intent
from .retriever import Retriever, Source
from .vector_store import VectorStore

logger = get_logger("rag.pipeline")


@dataclass
class RAGAnswer:
    """Full result of :meth:`RAGPipeline.answer` (frozen API contract)."""

    question: str
    answer: str
    grounded: bool   # True if answered from retrieved context
    refusal: bool    # True when the exact refusal string was returned
    sources: list    # list[Source]
    llm_provider: str
    llm_model: str
    retrieval_time: float   # seconds
    generation_time: float  # seconds
    meta: bool = False      # True for deterministic dataset/meta-scope answers


class RAGPipeline:
    """Retrieval-augmented answering strictly grounded in a supplied dataset."""

    def __init__(self, config: RAGConfig) -> None:
        load_env()  # no-op when no .env exists; keeps GROQ_API_KEY out of code
        self.config = config
        logger.info("Initialising RAG pipeline with config: %s", config.as_dict())

        self.data: pd.DataFrame = load_dataset(config.dataset_path)
        docs = build_documents(self.data)

        self.embedder = Embedder.cached(config.embedding_model)
        doc_embeddings = self.embedder.encode([doc["text"] for doc in docs])

        self.store = VectorStore(config.persist_dir, config.collection_name)
        self.store.build(docs, doc_embeddings)

        self.retriever = Retriever(
            embedder=self.embedder,
            store=self.store,
            top_k=config.top_k,
            min_similarity=config.min_similarity,
        )
        self.generator = Generator(llm_client=get_llm(config), config=config)
        logger.info(
            "RAG pipeline ready: %d documents indexed (provider=%s)",
            self.store.count(),
            config.llm_provider,
        )

    def retrieve(self, question: str, k: int | None = None) -> list[Source]:
        """Return the top-``k`` dataset records for ``question`` (similarity desc)."""
        return self.retriever.retrieve(question, k)

    def answer(self, question: str, k: int | None = None) -> RAGAnswer:
        """Answer ``question`` strictly from the dataset, refusing otherwise.

        Meta/scope questions ("What is this dataset about?", greetings,
        thanks, ...) are answered deterministically from the dataset stats
        themselves — no LLM call — and return ``meta=True``.  Everything
        else follows the unchanged gate -> generator -> post-check flow.
        """
        started = time.perf_counter()
        intent = meta_intent(question)
        if intent is not None:
            retrieval_time = time.perf_counter() - started
            logger.info("Meta intent '%s' detected; answering from dataset stats (no LLM)", intent)
            return RAGAnswer(
                question=question,
                answer=build_meta_answer(question, intent, self.data),
                grounded=True,
                refusal=False,
                sources=[],
                llm_provider=self.config.llm_provider,
                llm_model=self.config.llm_model,
                retrieval_time=retrieval_time,
                generation_time=0.0,
                meta=True,
            )
        sources = self.retrieve(question, k)
        retrieval_time = time.perf_counter() - started

        if not self.retriever.gate_passes(sources):
            logger.info(
                "Retrieval gate failed (best_similarity=%s < %.2f); refusing without LLM call",
                f"{sources[0].similarity:.3f}" if sources else "n/a",
                self.config.min_similarity,
            )
            return RAGAnswer(
                question=question,
                answer=REFUSAL_MESSAGE,
                grounded=False,
                refusal=True,
                sources=sources,
                llm_provider=self.config.llm_provider,
                llm_model=self.config.llm_model,
                retrieval_time=retrieval_time,
                generation_time=0.0,
            )

        started = time.perf_counter()
        answer_text = self.generator.generate(question, sources)
        generation_time = time.perf_counter() - started

        refused = is_refusal(answer_text)
        if refused:
            answer_text = REFUSAL_MESSAGE  # normalise paraphrases to the exact string
        return RAGAnswer(
            question=question,
            answer=answer_text,
            grounded=not refused,
            refusal=refused,
            sources=sources,
            llm_provider=self.config.llm_provider,
            llm_model=self.config.llm_model,
            retrieval_time=retrieval_time,
            generation_time=generation_time,
        )
