#!/usr/bin/env python
"""Build the ChromaDB index for a dataset and print dataset/index statistics.

Usage (from the project root)::

    python scripts/build_index.py
    python scripts/build_index.py --dataset data/college_faq.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.rag import RAGConfig, RAGPipeline  # noqa: E402
from src.rag.data_loader import read_raw_frame  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the FAQ vector index.")
    parser.add_argument("--dataset", default=RAGConfig.dataset_path, help="CSV/JSON dataset path")
    parser.add_argument("--persist-dir", default=RAGConfig.persist_dir, help="Chroma persistence dir")
    parser.add_argument("--collection", default=RAGConfig.collection_name, help="Chroma collection name")
    parser.add_argument("--embedding-model", default=RAGConfig.embedding_model, help="SentenceTransformer model")
    parser.add_argument("--provider", default=RAGConfig.llm_provider, help="LLM provider (mock|groq|ollama)")
    return parser.parse_args()


def directory_size_mb(path: Path) -> float:
    """Total size of ``path`` in MiB (0.0 when missing)."""
    if not path.exists():
        return 0.0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / (1024 * 1024)


def main() -> int:
    args = parse_args()
    raw_rows = len(read_raw_frame(args.dataset))
    config = RAGConfig(
        dataset_path=args.dataset,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        embedding_model=args.embedding_model,
        llm_provider=args.provider,
    )
    started = time.perf_counter()
    pipeline = RAGPipeline(config)
    elapsed = time.perf_counter() - started

    print("=" * 60)
    print("Index build summary")
    print("=" * 60)
    print(f"dataset            : {args.dataset}")
    print(f"rows (raw)         : {raw_rows}")
    print(f"rows (after clean) : {len(pipeline.data)}")
    print(f"categories         : {pipeline.data['category'].nunique()}")
    print(f"documents indexed  : {pipeline.store.count()}")
    print(f"embedding model    : {config.embedding_model} (dim={pipeline.embedder.dim})")
    print(f"collection         : {args.collection} @ {args.persist_dir}")
    print(f"index size on disk : {directory_size_mb(Path(args.persist_dir)):.1f} MiB")
    print(f"build time         : {elapsed:.1f}s")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
