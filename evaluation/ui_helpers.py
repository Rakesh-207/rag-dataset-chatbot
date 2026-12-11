"""UI-support helpers for ``app.py``.

Kept out of the Streamlit file to keep it under ~450 lines. Everything here
is defensive: the app must never crash because a helper could not read a
file or probe into pipeline internals.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

#: Directory where uploaded datasets are staged (outside the repo).
UPLOAD_DIR = Path(tempfile.gettempdir()) / "rag_chatbot_uploads"

#: Model picker catalogs shown in the sidebar, per provider. The first entry
#: of each list is the default. Groq list = live catalog verified on
#: 2026-12-11 (the Llama 3.x line was retired by Groq).
MODEL_CATALOGS = {
    "groq": ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b",
             "allam-2-7b"],
    "ollama": ["hf.co/LiquidAI/LFM2-1.2B-GGUF:Q4_K_M", "llama3.2:3b"],
    "mock": ["mock-extractive"],
}
#: Final picker option that reveals a free-text field for power users.
CUSTOM_MODEL_OPTION = "Custom…"


def default_provider() -> str:
    """Sidebar default: groq when a key is configured, offline mock otherwise."""
    return "groq" if os.getenv("GROQ_API_KEY") else "mock"


def render_model_picker(provider: str) -> str:
    """Render the sidebar model picker and return the chosen model ID.

    A provider-scoped dropdown (first catalog entry = default) plus a final
    ``Custom…`` option that reveals a free-text field for any other model
    ID, so power users lose nothing.
    """
    default = MODEL_CATALOGS[provider][0]
    options = MODEL_CATALOGS[provider] + [CUSTOM_MODEL_OPTION]
    pick = st.sidebar.selectbox(
        "Model", options, key=f"model_pick_{provider}",
        help="Pick a model from the list — “Custom…” reveals a free-text "
             "field for any other model ID.",
    )
    if pick != CUSTOM_MODEL_OPTION:
        return pick
    custom = st.sidebar.text_input(
        "Custom model ID", value=default, key=f"model_custom_{provider}",
        help=f"Any model ID accepted by {provider} (default: {default}).",
    )
    return custom.strip() or default


def sha12(data: bytes) -> str:
    """Short SHA-256 digest used for cache keys and temp file names."""
    return hashlib.sha256(data).hexdigest()[:12]


def normalize_to_csv(raw: bytes, name: str) -> bytes:
    """Convert an uploaded JSON dataset to CSV; pass CSV through unchanged.

    Accepts a JSON list of objects (or ``{"items": [...]}``) containing at
    least ``question`` and ``answer`` keys; ``id``/``category`` optional.
    """
    if name.lower().endswith(".json"):
        data = json.loads(raw.decode("utf-8"))
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        df = pd.DataFrame(data)
        cols = [c for c in ("id", "category", "question", "answer") if c in df.columns]
        missing = {"question", "answer"} - set(cols)
        if missing:
            raise ValueError(f"JSON dataset is missing required columns: {sorted(missing)}")
        return df[cols].to_csv(index=False).encode("utf-8")
    return raw


@st.cache_data(show_spinner=False)
def default_dataset_digest(path: str, mtime: float) -> str:
    """Content hash of the default dataset (mtime in the key invalidates it)."""
    p = Path(path)
    return sha12(p.read_bytes()) if p.exists() else "missing"


@st.cache_data(show_spinner=False)
def count_csv_rows(path: str, digest: str) -> int:
    """Row count of the dataset (best-effort; prefers non-null answers)."""
    p = Path(path)
    if not p.exists():
        return 0
    try:
        df = pd.read_csv(p)
        col = "answer" if "answer" in df.columns else df.columns[0]
        return int(df[col].notna().sum())
    except Exception:  # noqa: BLE001
        return 0


def pipeline_stats(pipeline, handle: dict) -> tuple[int, int, str]:
    """Return (dataset rows, index size, embedding model name).

    Both counts are best-effort: probe common pipeline attributes first
    (``data`` is the cleaned dataset, ``store`` the vector index), then
    fall back to the dataset file itself.
    """
    rows = None
    for attr in ("documents", "docs", "chunks", "records", "rows", "data"):
        value = getattr(pipeline, attr, None)
        if isinstance(value, list) and value:
            rows = len(value)
            break
        try:  # e.g. the cleaned dataset as a pandas DataFrame
            n = len(value)
        except TypeError:
            continue
        if isinstance(n, int) and n > 0:
            rows = n
            break
    if rows is None:
        rows = count_csv_rows(handle["path"], handle["digest"])

    index_size = None
    for attr in ("collection", "_collection", "store", "vector_store", "index"):
        obj = getattr(pipeline, attr, None)
        if obj is not None and hasattr(obj, "count"):
            try:
                index_size = int(obj.count())
                break
            except Exception:  # noqa: BLE001
                continue
    if index_size is None:
        index_size = rows

    model = getattr(getattr(pipeline, "config", None), "embedding_model",
                    "all-MiniLM-L6-v2")
    return rows, index_size, str(model).split("/")[-1]


def friendly_error(exc: Exception) -> str:
    """Map pipeline/LLM exceptions to short, actionable user messages."""
    msg = str(exc).lower()
    name = type(exc).__name__
    if "api key" in msg or "401" in msg or "auth" in msg:
        return ("Groq rejected the API key. Check GROQ_API_KEY in your .env, "
                "or switch the provider to Mock in the sidebar.")
    if any(t in msg for t in ("timeout", "timed out", "connection", "unreachable")):
        return ("The LLM backend timed out or is unreachable. Check your "
                "internet / Ollama server, then try again — or switch to Mock.")
    return (f"Something went wrong while answering ({name}). Please try "
            "again, or switch the provider to Mock in the sidebar.")


def conversation_markdown(messages: list[dict]) -> str:
    """Export the conversation as readable Markdown (download bonus)."""
    lines = ["# RAG Dataset Chatbot — conversation export",
             f"_{datetime.now():%Y-%m-%d %H:%M}_", ""]
    for m in messages:
        if m["role"] == "user":
            lines += [f"**🧑 You:** {m['content']}", ""]
            continue
        lines += [f"**🤖 Bot:** {m['content']}", ""]
        sources = (m.get("meta") or {}).get("sources") or []
        for i, s in enumerate(sources, start=1):
            lines.append(f"  - Source {i} [row {s.get('id')}] "
                         f"({s.get('category')}, sim {s.get('similarity'):.2f})")
        if sources:
            lines.append("")
    return "\n".join(lines)


def sanitize_collection_name(filename: str) -> str:
    """Derive a Chroma-safe collection name from an uploaded filename."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem)[:40] or "upload"
