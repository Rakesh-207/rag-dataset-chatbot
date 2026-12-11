"""Shared pytest fixtures and marker registration for the RAG engine tests."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from src.rag import RAGConfig, RAGPipeline  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Register the ``integration`` marker (real MiniLM model, slower)."""
    config.addinivalue_line(
        "markers",
        "integration: loads the real embedding model (slower; needs the "
        "one-time model download)",
    )


@pytest.fixture(scope="session")
def config() -> RAGConfig:
    """Default configuration used by integration tests."""
    return RAGConfig()


@pytest.fixture(scope="session")
def pipeline(config: RAGConfig) -> RAGPipeline:
    """One shared pipeline over the default dataset (expensive to build)."""
    return RAGPipeline(config)
