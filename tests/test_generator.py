"""Tests for :mod:`src.rag.generator` — prompts, refusal contract, mock path."""

from __future__ import annotations

from src.rag import REFUSAL_MESSAGE
from src.rag.config import RAGConfig
from src.rag.generator import Generator, is_refusal
from src.rag.llm import MockClient
from src.rag.retriever import Source


def _sources() -> list[Source]:
    return [
        Source(id=32, category="Hostel", question="What is the hostel fee?",
               answer="The hostel fee is 85000 rupees per year for AC.", similarity=0.82),
        Source(id=19, category="Fees & Scholarships", question="Hostel charges?",
               answer="AC rooms cost 85000 rupees per year.", similarity=0.71),
    ]


class TestRefusalContract:
    def test_refusal_message_is_exact_spec_string(self) -> None:
        assert REFUSAL_MESSAGE == "I could not find this information in the provided dataset."

    def test_is_refusal_matches_exact_string(self) -> None:
        assert is_refusal(REFUSAL_MESSAGE)

    def test_is_refusal_matches_paraphrase(self) -> None:
        assert is_refusal("Sorry, I could not find this information in the provided dataset. Anything else?")

    def test_is_refusal_false_for_normal_answer(self) -> None:
        assert not is_refusal("The hostel fee is 85000 rupees per year.")

    def test_is_refusal_true_for_blank(self) -> None:
        assert is_refusal("")
        assert is_refusal("   ")


class TestPrompts:
    def test_system_prompt_contains_grounding_rules(self) -> None:
        generator = Generator(MockClient(), RAGConfig())
        prompt = generator.build_system_prompt()
        assert "only" in prompt.lower()  # answer only from context
        assert "never" in prompt.lower()  # never guess/invent
        assert REFUSAL_MESSAGE in prompt  # exact refusal instruction

    def test_context_is_numbered_blocks(self) -> None:
        context = Generator.format_context(_sources())
        assert "[1] (Hostel) Q: What is the hostel fee?" in context
        assert "[2] (Fees & Scholarships) Q: Hostel charges?" in context
        assert context.index("[1]") < context.index("[2]")

    def test_user_prompt_contains_context_and_question(self) -> None:
        generator = Generator(MockClient(), RAGConfig())
        prompt = generator.build_user_prompt("What is the hostel fee?", _sources())
        assert prompt.startswith("Context:\n[1] (Hostel)")
        assert "Question: What is the hostel fee?" in prompt
        assert prompt.endswith("Answer:")


class TestGenerate:
    def test_mock_extractive_returns_top_source_answer(self) -> None:
        generator = Generator(MockClient(), RAGConfig())
        result = generator.generate("What is the hostel fee?", _sources())
        assert result == _sources()[0].answer

    def test_generate_without_sources_refuses(self) -> None:
        generator = Generator(MockClient(), RAGConfig())
        assert generator.generate("anything", []) == REFUSAL_MESSAGE

    def test_generate_returns_stripped_llm_output(self) -> None:
        class PaddedClient(MockClient):
            def chat(self, system_prompt: str, user_prompt: str) -> str:
                return f"  {super().chat(system_prompt, user_prompt)}\n "

        generator = Generator(PaddedClient(), RAGConfig())
        result = generator.generate("What is the hostel fee?", _sources())
        assert result == _sources()[0].answer
