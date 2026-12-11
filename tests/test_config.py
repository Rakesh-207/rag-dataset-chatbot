"""Tests for :mod:`src.rag.config` — defaults and environment loading."""

from __future__ import annotations

import os

import pytest

from src.rag.config import RAGConfig, load_env


class TestDefaults:
    def test_frozen_contract_defaults(self) -> None:
        config = RAGConfig()
        assert config.dataset_path == "data/college_faq.csv"
        assert config.persist_dir == "chroma_db"
        assert config.collection_name == "college_faq"
        assert config.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
        assert config.llm_provider == "mock"
        assert config.llm_model == "llama-3.1-8b-instant"
        assert config.top_k == 5
        assert config.min_similarity == pytest.approx(0.30)
        assert config.temperature == pytest.approx(0.1)
        assert config.max_context_docs == 5
        assert config.ollama_base_url == "http://localhost:11434"

    def test_as_dict_contains_all_fields(self) -> None:
        config = RAGConfig()
        payload = config.as_dict()
        assert payload["llm_provider"] == "mock"
        assert len(payload) == 11


class TestLoadEnv:
    def test_loads_file_into_environment(self, tmp_path, monkeypatch) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "GROQ_API_KEY=test-key-123\nLLM_PROVIDER=groq\nLLM_MODEL=test-model\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("LLM_MODEL", raising=False)

        loaded = load_env(env_file)
        assert loaded["GROQ_API_KEY"] == "test-key-123"
        assert os.environ["GROQ_API_KEY"] == "test-key-123"
        assert os.environ["LLM_PROVIDER"] == "groq"

    def test_does_not_override_existing_environment(self, tmp_path, monkeypatch) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("LLM_PROVIDER=ollama\n", encoding="utf-8")
        monkeypatch.setenv("LLM_PROVIDER", "groq")

        load_env(env_file)
        assert os.environ["LLM_PROVIDER"] == "groq"

    def test_missing_file_returns_empty_dict(self, tmp_path) -> None:
        assert load_env(tmp_path / "does-not-exist.env") == {}

    def test_from_env_overrides_provider_settings(self, tmp_path, monkeypatch) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "LLM_PROVIDER=ollama\nLLM_MODEL=llama3\nOLLAMA_BASE_URL=http://127.0.0.1:9999\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("LLM_PROVIDER", raising=False)
        monkeypatch.delenv("LLM_MODEL", raising=False)
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

        config = RAGConfig.from_env(env_file)
        assert config.llm_provider == "ollama"
        assert config.llm_model == "llama3"
        assert config.ollama_base_url == "http://127.0.0.1:9999"
        # Dataset settings are untouched by the environment.
        assert config.dataset_path == RAGConfig().dataset_path
