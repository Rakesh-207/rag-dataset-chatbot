#!/usr/bin/env python
"""Terminal demo for the RAG engine.

Usage (from the project root)::

    python scripts/demo_cli.py --question "What is the hostel fee?"
    python scripts/demo_cli.py                      # interactive mode
    python scripts/demo_cli.py --provider groq      # real LLM (needs GROQ_API_KEY)

Results print to stdout; internal logs go to stderr (Streamlit owns stdout).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag import RAGAnswer, RAGConfig, RAGPipeline, REFUSAL_MESSAGE  # noqa: E402
from src.rag.config import load_env  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="College FAQ RAG demo (terminal).")
    parser.add_argument("--question", help="Single question; omit for interactive mode")
    parser.add_argument("--provider", default=RAGConfig.llm_provider, help="mock|groq|ollama")
    parser.add_argument("--model", default=None, help="LLM model name (defaults to config)")
    parser.add_argument("--dataset", default=RAGConfig.dataset_path, help="CSV/JSON dataset path")
    parser.add_argument("--k", type=int, default=RAGConfig.top_k, help="Top-k sources")
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=RAGConfig.min_similarity,
        help="Retrieval gate threshold",
    )
    return parser.parse_args()


def print_result(result: RAGAnswer) -> None:
    status = "REFUSAL" if result.refusal else "GROUNDED"
    print("-" * 60)
    print(f"[{status}] provider={result.llm_provider} model={result.llm_model}")
    print(f"retrieval {result.retrieval_time * 1000:.0f} ms | generation {result.generation_time * 1000:.0f} ms")
    print("-" * 60)
    print(result.answer)
    if result.sources:
        print("-" * 60)
        print("Top sources:")
        for rank, source in enumerate(result.sources, start=1):
            print(f"  {rank}. ({source.category}, id={source.id}) similarity={source.similarity:.3f}")
            print(f"     Q: {source.question}")
    print()


def main() -> int:
    args = parse_args()
    load_env()
    config = RAGConfig(
        dataset_path=args.dataset,
        llm_provider=args.provider,
        llm_model=args.model or RAGConfig.llm_model,
        top_k=args.k,
        min_similarity=args.min_similarity,
    )
    pipeline = RAGPipeline(config)
    print(f"RAG ready ({len(pipeline.data)} clean rows, provider={config.llm_provider}).")
    print('Type a question (or "quit" to exit).')

    questions = [args.question] if args.question else None
    while True:
        if questions is None:
            try:
                typed = input("\nQ> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                return 0
            if not typed or typed.lower() in {"quit", "exit", "q"}:
                print("Bye!")
                return 0
            question = typed
        else:
            question = questions.pop()
        print_result(pipeline.answer(question))
        if questions is not None:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
