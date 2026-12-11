"""Integration tests for the end-to-end :class:`RAGPipeline` (real model)."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass

import pytest

from src.rag import RAGAnswer, RAGConfig, RAGPipeline, REFUSAL_MESSAGE
from src.rag.retriever import Source

pytestmark = pytest.mark.integration


class TestInDatasetAnswers:
    def test_answer_matches_dataset_with_mock(self, pipeline: RAGPipeline) -> None:
        result = pipeline.answer("What is the hostel fee?")
        assert isinstance(result, RAGAnswer)
        assert result.grounded is True
        assert result.refusal is False
        assert result.answer == result.sources[0].answer  # mock is extractive
        assert result.sources[0].category in {"Hostel", "Fees & Scholarships"}

    def test_answer_contract_fields(self, pipeline: RAGPipeline) -> None:
        result = pipeline.answer("What is the library timing?")
        assert result.llm_provider == "mock"
        assert result.llm_model == RAGConfig.llm_model
        assert result.retrieval_time >= 0.0
        assert result.generation_time >= 0.0
        assert result.question == "What is the library timing?"
        assert all(isinstance(source, Source) for source in result.sources)

    def test_rag_answer_is_dataclass(self) -> None:
        assert is_dataclass(RAGAnswer)
        assert is_dataclass(Source)
        payload = asdict(
            RAGAnswer(
                question="q",
                answer="a",
                grounded=True,
                refusal=False,
                sources=[],
                llm_provider="mock",
                llm_model="m",
                retrieval_time=0.1,
                generation_time=0.1,
            )
        )
        assert payload["grounded"] is True

    def test_custom_k_limits_sources(self, pipeline: RAGPipeline) -> None:
        result = pipeline.answer("How do I apply for admission?", k=2)
        assert len(result.sources) <= 2


class TestOutOfDatasetRefusal:
    def test_clearly_out_of_dataset_question_refuses(self, pipeline: RAGPipeline) -> None:
        result = pipeline.answer("What is the capital of France?")
        assert result.refusal is True
        assert result.grounded is False
        assert result.answer == REFUSAL_MESSAGE  # EXACT refusal string
        assert result.generation_time == 0.0  # LLM must not have been called

    def test_nonsense_question_refuses(self, pipeline: RAGPipeline) -> None:
        result = pipeline.answer("How do I fix a quantum flux capacitor?")
        assert result.refusal is True
        assert result.answer == REFUSAL_MESSAGE

    def test_gate_blocks_even_with_llm_available(self) -> None:
        # min_similarity = 0.99 -> gate always fails -> refusal without LLM call.
        pipeline = RAGPipeline(RAGConfig(min_similarity=0.99))
        result = pipeline.answer("What is the mess fee?")
        assert result.refusal is True
        assert result.answer == REFUSAL_MESSAGE
        assert result.sources, "sources are still returned for transparency"


class TestCustomDataset:
    def test_pipeline_works_with_custom_dataset(self, tmp_path) -> None:
        dataset = tmp_path / "mini.csv"
        dataset.write_text(
            "id,category,question,answer\n"
            '1,Appliance,How long is the blender warranty?,The blender warranty lasts 2 years.\n'
            '2,Appliance,Is the blender dishwasher safe?,The jar is dishwasher safe but the base is not.\n'
            '3,Appliance,What is the blender wattage?,The blender uses 900 watts.\n',
            encoding="utf-8",
        )
        pipeline = RAGPipeline(
            RAGConfig(
                dataset_path=str(dataset),
                persist_dir=str(tmp_path / "db"),
                collection_name="mini_faq",
            )
        )
        assert len(pipeline.data) == 3
        result = pipeline.answer("How long is the warranty?")
        assert result.grounded is True
        assert "2 years" in result.answer
