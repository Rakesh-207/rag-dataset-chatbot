"""Pipeline configuration and ``.env`` loading.

:class:`RAGConfig` is the single source of truth for every pipeline knob and
is part of the frozen API contract with the Streamlit UI.  Secrets such as
``GROQ_API_KEY`` are never stored on the config object; they are read from
the process environment (optionally populated from a local ``.env`` file via
:func:`load_env`) so no credentials can be hardcoded or committed.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, load_dotenv

#: Project root (the directory containing ``src/``), used to locate ``.env``.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_ENV_PATH: Path = PROJECT_ROOT / ".env"


def load_env(env_path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Load a ``.env`` file into the process environment.

    Args:
        env_path: Explicit path to a ``.env`` file.  When omitted, the
            project root ``.env`` is used if it exists.

    Returns:
        Mapping of the variables found in the file (empty dict when the file
        is missing).  Values are also exported into ``os.environ`` without
        overwriting variables that are already set.
    """
    path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not path.is_file():
        return {}
    values = {key: value for key, value in dotenv_values(path).items() if value is not None}
    load_dotenv(path, override=False)
    return values


@dataclass
class RAGConfig:
    """Configuration for :class:`~src.rag.pipeline.RAGPipeline`."""

    dataset_path: str = "data/college_faq.csv"
    persist_dir: str = "chroma_db"
    collection_name: str = "college_faq"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "mock"  # "groq" | "ollama" | "mock"
    llm_model: str = "llama-3.1-8b-instant"
    top_k: int = 5
    min_similarity: float = 0.30  # retrieval gate; below best similarity -> refuse
    temperature: float = 0.1
    max_context_docs: int = 5
    ollama_base_url: str = "http://localhost:11434"

    def as_dict(self) -> dict[str, Any]:
        """Return the config as a plain dict (useful for UI sidebars/logs)."""
        return asdict(self)

    @classmethod
    def from_env(cls, env_path: str | os.PathLike[str] | None = None) -> "RAGConfig":
        """Build a config, overriding provider settings from the environment.

        Reads ``LLM_PROVIDER``, ``LLM_MODEL`` and ``OLLAMA_BASE_URL`` (after
        optionally loading ``env_path``).  Data/dataset settings are not
        environment concerns and keep their defaults.
        """
        load_env(env_path)
        defaults = cls()
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", defaults.llm_provider),
            llm_model=os.getenv("LLM_MODEL", defaults.llm_model),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", defaults.ollama_base_url),
        )
