"""Prompt construction and grounded answer generation.

The grounding rule (graded) is enforced in three layers:

1. **Retrieval gate** (in :class:`~src.rag.pipeline.RAGPipeline`): below
   ``min_similarity`` the LLM is never called and the exact refusal string is
   returned.
2. **System prompt**: instructs the model to answer ONLY from the numbered
   context blocks and to reply with exactly :data:`REFUSAL_MESSAGE` when the
   context does not contain the answer.
3. **Post-generation check** (see :func:`is_refusal`): any model reply
   containing "could not find" is treated as a refusal.
"""

from __future__ import annotations

from .config import RAGConfig
from .llm import LLMClient
from .logging_util import get_logger
from .retriever import Source

logger = get_logger("rag.generator")

#: EXACT refusal sentence required by the assignment spec.
REFUSAL_MESSAGE = "I could not find this information in the provided dataset."

_SYSTEM_PROMPT = f"""You are a factual question-answering assistant for a college FAQ dataset.
Strict rules:
1. Answer ONLY using the numbered context blocks provided in the user message.
2. Never use outside knowledge, never guess, and never invent facts.
3. If the context does not contain the information needed to answer, reply with exactly this sentence and nothing else: {REFUSAL_MESSAGE}
4. Keep the answer concise: at most 4 sentences, no preamble, no headings."""


def is_refusal(text: str) -> bool:
    """True when a generated answer must be treated as a refusal.

    Matches the exact refusal sentence (case-insensitive) or any reply
    containing "could not find", which covers LLM paraphrases of the rule.
    """
    lowered = (text or "").strip().lower()
    return not lowered or REFUSAL_MESSAGE.lower() in lowered or "could not find" in lowered


class Generator:
    """Builds grounded prompts and produces the final answer string."""

    def __init__(self, llm_client: LLMClient, config: RAGConfig) -> None:
        self.llm_client = llm_client
        self.config = config

    @staticmethod
    def format_context(sources: list[Source]) -> str:
        """Render sources as numbered blocks: ``[1] (Category) Q: ... A: ...``."""
        return "\n\n".join(
            f"[{index}] ({source.category}) Q: {source.question}\nA: {source.answer}"
            for index, source in enumerate(sources, start=1)
        )

    def build_system_prompt(self) -> str:
        """Return the grounding system prompt (includes the exact refusal sentence)."""
        return _SYSTEM_PROMPT

    def build_user_prompt(self, question: str, sources: list[Source]) -> str:
        """Return the user message with numbered context + the question."""
        return (
            f"Context:\n{self.format_context(sources)}\n\nQuestion: {question}\nAnswer:"
        )

    def generate(self, question: str, sources: list[Source]) -> str:
        """Generate an answer for ``question`` grounded in ``sources``.

        Returns :data:`REFUSAL_MESSAGE` when no sources are supplied or when
        the backend returns an empty reply; otherwise the raw LLM answer
        (stripped).  Refusal *detection* is done by :func:`is_refusal` in the
        pipeline so retrieved-but-refused answers stay distinguishable.
        """
        if not sources:
            logger.warning("generate() called without sources; returning refusal")
            return REFUSAL_MESSAGE
        user_prompt = self.build_user_prompt(question.strip(), sources)
        response = (self.llm_client.chat(self.build_system_prompt(), user_prompt) or "").strip()
        if not response:
            logger.warning("LLM returned an empty response; treating as refusal")
            return REFUSAL_MESSAGE
        return response
