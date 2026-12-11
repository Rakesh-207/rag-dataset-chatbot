"""LLM clients behind one interface.

``get_llm(config)`` returns the client selected by ``config.llm_provider``:

* ``"groq"``   -> :class:`GroqClient`   (Groq cloud API, needs ``GROQ_API_KEY``)
* ``"ollama"`` -> :class:`OllamaClient` (local Ollama daemon, no API key)
* ``"mock"``   -> :class:`MockClient`   (offline, deterministic, extractive)

All clients expose ``chat(system_prompt, user_prompt) -> str`` and a
descriptive ``name`` property so the pipeline/UI can display the backend.
No API keys are ever hardcoded; Groq reads ``GROQ_API_KEY`` from the process
environment (populated from ``.env`` by :func:`src.rag.config.load_env`).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import requests
from groq import Groq

from .config import RAGConfig
from .logging_util import get_logger

logger = get_logger("rag.llm")


class LLMClient(ABC):
    """Common interface for every LLM backend."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable backend identifier, e.g. ``"groq:llama-3.1-8b-instant"``."""

    @abstractmethod
    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's reply for a (system, user) prompt pair."""


class GroqClient(LLMClient):
    """Groq cloud chat client (OpenAI-compatible SDK)."""

    def __init__(self, model: str, api_key: str | None, temperature: float = 0.1) -> None:
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your "
                "key from https://console.groq.com/keys (never commit .env)."
            )
        self._model = model
        self._temperature = temperature
        self._client = Groq(api_key=api_key)
        logger.info("Groq client initialised (model=%s)", model)

    @property
    def name(self) -> str:
        return f"groq:{self._model}"

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=self._temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        return content or ""


class OllamaClient(LLMClient):
    """Local Ollama client speaking to ``{base_url}/api/chat``."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        timeout: float = 30.0,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout = timeout
        logger.info("Ollama client initialised (model=%s, base_url=%s)", model, base_url)

    @property
    def name(self) -> str:
        return f"ollama:{self._model}"

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": self._temperature},
        }
        try:
            response = requests.post(
                f"{self._base_url}/api/chat", json=payload, timeout=self._timeout
            )
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"Ollama daemon unreachable at {self._base_url}. Start it with "
                f"'ollama serve' and pull the model with 'ollama pull {self._model}'."
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                f"Ollama request timed out after {self._timeout}s "
                f"(model={self._model})."
            ) from exc
        if response.status_code != 200:
            raise RuntimeError(
                f"Ollama API returned HTTP {response.status_code}: {response.text[:200]}"
            )
        data = response.json()
        content: str = data.get("message", {}).get("content", "")
        return content or ""


class MockClient(LLMClient):
    """Offline, deterministic extractive client for tests/CI/air-gapped demos.

    ``chat`` receives the fully formatted user prompt built by
    :class:`~src.rag.generator.Generator` (numbered ``[n] (Category)`` context
    blocks followed by the question).  It returns the answer text of the
    *first* context block — i.e. the text after the first ``A:`` marker —
    which is the most similar retrieved record.  Returns an empty string when
    no context block is present (the generator turns that into a refusal).
    """

    name = "mock"

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        answer_lines: list[str] = []
        collecting = False
        for line in user_prompt.splitlines():
            if not collecting:
                if line.lstrip().startswith("A:"):
                    collecting = True
                    answer_lines.append(line.split("A:", 1)[1])
                continue
            # A new context block or the question line ends the first block.
            if line.startswith("[") or line.startswith("Question:"):
                break
            answer_lines.append(line)
        return " ".join(part.strip() for part in answer_lines if part.strip()).strip()


def get_llm(config: RAGConfig) -> LLMClient:
    """Factory returning the LLM client selected by ``config.llm_provider``."""
    provider = (config.llm_provider or "mock").strip().lower()
    if provider == "groq":
        return GroqClient(
            model=config.llm_model,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=config.temperature,
        )
    if provider == "ollama":
        return OllamaClient(
            model=config.llm_model,
            base_url=config.ollama_base_url,
            temperature=config.temperature,
        )
    if provider == "mock":
        return MockClient()
    raise ValueError(
        f"Unknown llm_provider '{config.llm_provider}'. "
        "Supported providers: 'groq', 'ollama', 'mock'."
    )
