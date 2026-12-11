"""RAG engine package for the college FAQ dataset chatbot.

Exposes the frozen public API consumed by the Streamlit UI::

    from src.rag import RAGConfig, RAGPipeline, RAGAnswer, Source, REFUSAL_MESSAGE
"""

from .config import RAGConfig, load_env
from .generator import REFUSAL_MESSAGE, Generator, is_refusal
from .llm import get_llm
from .meta import (
    INTENT_CAPABILITY,
    INTENT_GREETING,
    INTENT_IDENTITY,
    INTENT_SCOPE,
    INTENT_THANKS,
    build_meta_answer,
    build_refusal_hint,
    meta_intent,
)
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
    "meta_intent",
    "build_meta_answer",
    "build_refusal_hint",
    "INTENT_SCOPE",
    "INTENT_IDENTITY",
    "INTENT_CAPABILITY",
    "INTENT_GREETING",
    "INTENT_THANKS",
]
