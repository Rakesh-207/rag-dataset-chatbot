"""Tests for :mod:`src.rag.llm` — clients and factory (all offline)."""

from __future__ import annotations

import pytest

from src.rag.config import RAGConfig
from src.rag.llm import GroqClient, LLMClient, MockClient, OllamaClient, get_llm

_CONTEXT_PROMPT = (
    "Context:\n"
    "[1] (Hostel) Q: What is the hostel fee?\nA: 85000 rupees per year for AC.\n\n"
    "[2] (Library) Q: Library timings?\nA: 8 AM to 10 PM.\n\n"
    "Question: What is the hostel fee?\nAnswer:"
)


class TestMockClient:
    def test_is_llm_client(self) -> None:
        assert isinstance(MockClient(), LLMClient)

    def test_extracts_first_block_answer(self) -> None:
        client = MockClient()
        assert client.chat("system", _CONTEXT_PROMPT) == "85000 rupees per year for AC."

    def test_no_context_returns_empty_string(self) -> None:
        assert MockClient().chat("system", "Question: hi?\nAnswer:") == ""

    def test_fully_offline(self) -> None:
        # MockClient must never touch the network: it is pure string handling.
        client = MockClient()
        assert client.chat("", _CONTEXT_PROMPT) == client.chat("", _CONTEXT_PROMPT)


class TestGroqClient:
    def test_requires_api_key(self, monkeypatch) -> None:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
            GroqClient(model="llama-3.1-8b-instant", api_key=None)


class TestOllamaClient:
    def test_unreachable_daemon_raises_fast(self) -> None:
        client = OllamaClient(
            model="llama3",
            base_url="http://127.0.0.1:59993",  # nothing listens here
            timeout=1.0,
        )
        with pytest.raises(RuntimeError, match="Ollama daemon unreachable"):
            client.chat("system", "user")

    def test_is_llm_client(self) -> None:
        assert isinstance(
            OllamaClient(model="llama3", base_url="http://127.0.0.1:59993"), LLMClient
        )


class TestGetLLMFactory:
    def test_mock_provider_returns_mock_client(self) -> None:
        assert isinstance(get_llm(RAGConfig(llm_provider="mock")), MockClient)

    def test_groq_provider_uses_env_key(self, monkeypatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        client = get_llm(RAGConfig(llm_provider="groq", llm_model="llama-3.1-8b-instant"))
        assert isinstance(client, GroqClient)
        assert client.name == "groq:llama-3.1-8b-instant"

    def test_groq_provider_without_key_raises(self, monkeypatch) -> None:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
            get_llm(RAGConfig(llm_provider="groq"))

    def test_unknown_provider_raises_clear_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown llm_provider 'wizard'"):
            get_llm(RAGConfig(llm_provider="wizard"))

    def test_names_are_descriptive(self) -> None:
        assert MockClient().name == "mock"
        ollama = OllamaClient(model="llama3", base_url="http://127.0.0.1:59993")
        assert ollama.name == "ollama:llama3"
