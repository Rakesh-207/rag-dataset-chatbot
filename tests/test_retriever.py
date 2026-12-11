"""Integration tests for retrieval (real MiniLM embeddings, marked slow)."""

from __future__ import annotations

import pytest

from src.rag import RAGConfig, RAGPipeline
from src.rag.retriever import Retriever, Source

pytestmark = pytest.mark.integration


class TestRetrieve:
    def test_factual_question_hits_right_category(self, pipeline: RAGPipeline) -> None:
        sources = pipeline.retrieve("What is the hostel fee for an AC room?")
        assert sources, "retrieval returned no sources"
        assert sources[0].similarity >= pipeline.config.min_similarity
        assert sources[0].category in {"Hostel", "Fees & Scholarships"}
        assert "85,000" in sources[0].answer or "85000" in sources[0].answer.replace(",", "")

    def test_sources_sorted_by_similarity_desc(self, pipeline: RAGPipeline) -> None:
        sources = pipeline.retrieve("How many books can I borrow from the library?")
        similarities = [source.similarity for source in sources]
        assert similarities == sorted(similarities, reverse=True)

    def test_respects_custom_k(self, pipeline: RAGPipeline) -> None:
        sources = pipeline.retrieve("What is the placement rate?", k=2)
        assert 1 <= len(sources) <= 2

    def test_blank_question_returns_no_sources(self, pipeline: RAGPipeline) -> None:
        assert pipeline.retrieve("   ") == []

    def test_sources_are_dataclass_sources(self, pipeline: RAGPipeline) -> None:
        sources = pipeline.retrieve("What is the exam fee?")
        assert all(isinstance(source, Source) for source in sources)
        source = sources[0]
        assert isinstance(source.id, int)
        assert isinstance(source.similarity, float)


class TestGate:
    def test_gate_passes_for_in_dataset_question(self, pipeline: RAGPipeline) -> None:
        sources = pipeline.retrieve("What is the library timing?")
        assert pipeline.retriever.gate_passes(sources)

    def test_gate_fails_when_threshold_impossible(self) -> None:
        pipeline = RAGPipeline(RAGConfig(min_similarity=0.99))
        sources = pipeline.retrieve("What is the library timing?")
        assert not pipeline.retriever.gate_passes(sources)

    def test_gate_fails_for_empty_sources(self, pipeline: RAGPipeline) -> None:
        assert not pipeline.retriever.gate_passes([])
