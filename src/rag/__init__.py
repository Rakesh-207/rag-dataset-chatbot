"""RAG engine package for the college FAQ dataset chatbot.

Exposes the frozen public API consumed by the Streamlit UI::

    from src.rag import RAGConfig, RAGPipeline, RAGAnswer, Source, REFUSAL_MESSAGE
"""

from .config import RAGConfig, load_env
from .generator import REFUSAL_MESSAGE, Generator, is_refusal
from .llm import get_llm
from .pipeline import RAGAnswer, RAGPipeline, Source

__all__ = [
    "RAGConfig",
    "load_env",
    "RAGPipeline",
    "RAGAnswer",
    "Source",
    "Generator",
    "REFUSAL_MESSAGE",
    "is_refusal",
    "get_llm",
]
