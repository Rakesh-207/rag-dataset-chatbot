"""Streamlit chat UI for the RAG dataset-grounded chatbot.

Run with::

    .venv/bin/streamlit run app.py

Answers STRICTLY from the loaded dataset (default ``data/college_faq.csv``);
when a question is not covered, the pipeline refuses with a fixed message
instead of hallucinating. Works fully offline via the ``mock`` provider.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Make repo-root imports work regardless of where streamlit is launched from.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.run_evaluation import (  # noqa: E402
    DEFAULT_DATASET,
    build_report,
    run_cases,
    summarize,
)
from evaluation.test_questions import EVAL_CASES  # noqa: E402
from evaluation.ui_helpers import (  # noqa: E402
    UPLOAD_DIR,
    conversation_markdown,
    default_dataset_digest,
    default_provider,
    friendly_error,
    normalize_to_csv,
    pipeline_stats,
    render_model_picker,
    sanitize_collection_name,
    sha12,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REFUSAL_FALLBACK = "I could not find this information in the provided dataset."
DEFAULT_DATASET_PATH = REPO_ROOT / DEFAULT_DATASET

PROVIDERS = {
    # key: (selectbox label, status hint under the selector)
    "mock": ("Mock — offline (no key needed)",
             "✅ Extractive answers, fully offline. Great for demos without keys."),
    "groq": ("Groq — cloud API",
             "🔑 Requires GROQ_API_KEY in .env — falls back to Mock if missing."),
    "ollama": ("Ollama — local server",
               "🖥 Requires a running Ollama server "
               "(default http://localhost:11434)."),
}
_WELCOME = ("👋 Ask me anything about the college — admissions, fees, hostels, "
            "placements, library… I answer **strictly from the loaded dataset** "
            "and refuse when the answer isn't in it.")


# ---------------------------------------------------------------------------
# Engine loading (guarded so the app ALWAYS starts, even before src/ exists)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_rag_module():
    """Import src.rag lazily; cached so a missing engine fails once, softly."""
    from src.rag import (  # noqa: F401
        REFUSAL_MESSAGE,
        RAGConfig,
        RAGPipeline,
        build_refusal_hint,
    )

    return RAGConfig, RAGPipeline, REFUSAL_MESSAGE, build_refusal_hint


def refusal_hint_text(pipeline) -> str:
    """Deterministic topic hint rendered below refusals ('' if engine absent)."""
    if pipeline is None:
        return ""
    try:
        _, _, _, build_refusal_hint = load_rag_module()
        return build_refusal_hint(pipeline.data)
    except Exception:  # noqa: BLE001 — hint is cosmetic, never break the chat
        return ""


@st.cache_resource(show_spinner="Building RAG pipeline — embedding dataset…")
def build_pipeline(path: str, digest: str, collection: str, persist_dir: str,
                   provider: str, model: str, top_k: int, min_similarity: float,
                   temperature: float):
    """Build (and cache) the RAGPipeline.

    Keyed on dataset identity (path + hash), persist location and provider
    parameters, so settings always take effect while repeated messages reuse
    the same embedded index.
    """
    RAGConfig, RAGPipeline, _, _ = load_rag_module()
    config = RAGConfig(
        dataset_path=path,
        persist_dir=persist_dir,
        collection_name=collection,
        llm_provider=provider,
        llm_model=model,
        top_k=top_k,
        min_similarity=min_similarity,
        temperature=temperature,
    )
    return RAGPipeline(config)


def resolve_provider(provider: str) -> tuple[str, Optional[str]]:
    """Downgrade Groq → Mock when no API key is configured."""
    if provider == "groq" and not os.getenv("GROQ_API_KEY"):
        return "mock", ("GROQ_API_KEY is not set. Add it to your .env file "
                        "(see “.env setup” below) — falling back to the "
                        "offline Mock provider for now.")
    return provider, None


def get_engine():
    """Resolve sidebar settings into a cached pipeline (or None on failure)."""
    s = st.session_state.settings
    provider, warning = resolve_provider(s["provider"])
    if warning:
        st.sidebar.warning(warning)
    try:
        return build_pipeline(
            s["path"], s["digest"], s["collection"], s["persist_dir"],
            provider, s["model"], s["top_k"], s["min_similarity"],
            s["temperature"],
        )
    except Exception as exc:  # noqa: BLE001 — never crash the app
        st.sidebar.error(
            f"Could not build the RAG pipeline: **{type(exc).__name__}** — {exc}. "
            "Check that the dataset file exists and src/rag works.")
        return None


# ---------------------------------------------------------------------------
# Dataset handling (upload bonus feature)
# ---------------------------------------------------------------------------
def dataset_handle() -> dict:
    """Return {path, digest, collection, persist_dir, label} for the dataset."""
    uploaded = st.session_state.get("dataset_upload")
    if uploaded is not None:
        raw = uploaded.getvalue()
        digest = sha12(raw)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = UPLOAD_DIR / f"{sanitize_collection_name(uploaded.name)}_{digest}.csv"
        try:
            csv_path.write_bytes(normalize_to_csv(raw, uploaded.name))
        except Exception as exc:  # noqa: BLE001
            st.sidebar.error(f"Could not parse the uploaded dataset: {exc}")
        else:
            return {
                "path": str(csv_path),
                "digest": digest,
                "collection": sanitize_collection_name(uploaded.name),
                "persist_dir": str(UPLOAD_DIR / f"chroma_{digest}"),
                "label": f"upload: {uploaded.name}",
            }
    mtime = (DEFAULT_DATASET_PATH.stat().st_mtime
             if DEFAULT_DATASET_PATH.exists() else 0.0)
    return {
        "path": str(DEFAULT_DATASET_PATH),
        "digest": default_dataset_digest(str(DEFAULT_DATASET_PATH), mtime),
        "collection": "college_faq",
        "persist_dir": str(REPO_ROOT / "chroma_db"),
        "label": DEFAULT_DATASET,
    }


def _reset_dataset() -> None:
    """Button callback: drop the upload and clear the (now stale) chat."""
    st.session_state.dataset_upload = None
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(handle: dict, refusal_message: str) -> None:
    """Sidebar: settings, dataset upload, help expanders."""
    st.sidebar.header("⚙️ Configuration")

    provider = st.sidebar.selectbox(
        "LLM provider", list(PROVIDERS),
        index=list(PROVIDERS).index(default_provider()),
        format_func=lambda p: PROVIDERS[p][0],
        help="Mock works offline; Groq/Ollama generate fluent answers.",
    )
    st.sidebar.caption(PROVIDERS[provider][1])
    model = render_model_picker(provider)
    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.1, 0.05,
                                    help="Lower = more deterministic answers.")
    top_k = st.sidebar.slider("Top-K retrieved documents", 1, 10, 5,
                              help="Dataset passages retrieved per question.")
    min_similarity = st.sidebar.slider(
        "Similarity threshold", 0.0, 1.0, 0.30, 0.05,
        help="If the best match scores below this, the bot refuses instead "
             "of guessing.")
    show_sources = st.sidebar.checkbox("Show retrieved sources", value=True,
                                       key="show_sources")

    st.session_state.settings = {
        "provider": provider,
        "model": model,
        "temperature": float(temperature),
        "top_k": int(top_k),
        "min_similarity": float(min_similarity),
        "show_sources": bool(show_sources),
        **handle,
    }

    with st.sidebar.expander("📤 Upload your own dataset (CSV/JSON)"):
        st.file_uploader(
            "CSV with columns id,category,question,answer — or a JSON list of "
            "those objects. Replaces the default dataset.",
            type=["csv", "json"], key="dataset_upload",
        )
        st.button("↺ Reset to default dataset", on_click=_reset_dataset,
                  disabled=st.session_state.get("dataset_upload") is None,
                  help="Clears the upload and the conversation.")

    with st.sidebar.expander("🧠 How it works"):
        st.markdown(
            "1. Your question is embedded with **all-MiniLM-L6-v2**.\n"
            "2. A **ChromaDB** vector index returns the top-K most similar "
            "Q/A pairs from the dataset (cosine similarity).\n"
            "3. Those pairs are the LLM's **only** grounding context.\n"
            "4. If the best match scores below the similarity threshold, the "
            f"bot refuses: *{refusal_message}*\n\n"
            "No relevant context → no answer: hallucination is structurally "
            "impossible."
        )
    with st.sidebar.expander("🔑 .env setup"):
        st.markdown(
            "Create a `.env` file in the project root:\n\n"
            "```env\n"
            "GROQ_API_KEY=gsk_...        # optional, enables Groq\n"
            "LLM_PROVIDER=groq           # mock | groq | ollama\n"
            "LLM_MODEL=llama-3.1-8b-instant\n"
            "OLLAMA_BASE_URL=http://localhost:11434\n"
            "```\n\n"
            "Without a key the app runs on **Mock** (offline, extractive)."
        )


# ---------------------------------------------------------------------------
# Chat rendering
# ---------------------------------------------------------------------------
def render_sources(sources: list[dict]) -> None:
    """Render the retrieved evidence for one answer."""
    with st.expander(f"📚 Sources (top-{len(sources)}, cosine similarity)"):
        for i, src in enumerate(sources, start=1):
            sim = min(max(float(src.get("similarity", 0.0)), 0.0), 1.0)
            st.markdown(
                f"**{i}.** similarity **{sim:.2f}** · row id "
                f"`{src.get('id', '?')}` · category `{src.get('category', 'general')}`"
            )
            st.progress(sim, text=f"cosine similarity {sim:.2f}")
            st.markdown(f"> **Q:** {src.get('question', '')}\n>\n"
                        f"> **A:** {src.get('answer', '')}")
            if i < len(sources):
                st.divider()


def render_assistant_message(content: str, meta: dict, show_sources: bool,
                             min_similarity: float, refusal_hint: str = "") -> None:
    """Render one assistant bubble (answer / refusal / error + latency).

    Refusals additionally show a small muted topic hint BELOW the message —
    it guides the user toward askable topics and is never part of the answer
    text itself.
    """
    if meta.get("error"):
        st.error(content)
        return
    if meta.get("welcome"):
        st.markdown(content)
        return
    if meta.get("refusal"):
        st.markdown(f"⚠️ *{content}*")  # grounded refusal — rendered verbatim
        st.caption(f"Not found in dataset — best similarity "
                   f"{meta.get('best_similarity', 0.0):.2f} is below the "
                   f"threshold ({min_similarity:.2f}).")
        if refusal_hint:  # guidance lives in the UI layer only, never in the answer
            st.caption(f"💡 {refusal_hint}")
    else:
        st.markdown(content)
        if meta.get("meta"):
            st.caption("📋 Deterministic dataset answer — derived directly "
                       "from the loaded data, no LLM involved.")
        elif meta.get("grounded") is False:
            st.caption("⚠️ Low grounding confidence — treat this answer with care.")
    if show_sources and meta.get("sources"):
        render_sources(meta["sources"])
    st.caption(f"⏱ retrieval {meta.get('retrieval_time', 0.0):.2f}s · generation "
               f"{meta.get('generation_time', 0.0):.2f}s · "
               f"{meta.get('provider', '?')} / {meta.get('model', '?')}")


def handle_prompt(pipeline, refusal_hint: str = "") -> None:
    """Read chat input, run the pipeline, render and store the exchange."""
    prompt = st.chat_input("Ask a question about the dataset…")
    if not prompt:
        return
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the dataset and generating a grounded answer…"):
            try:
                rag = pipeline.answer(prompt, k=st.session_state.settings["top_k"])
            except Exception as exc:  # noqa: BLE001 — friendly, never a traceback
                friendly = friendly_error(exc)
                st.error(friendly)
                st.error(friendly)
                st.session_state.messages.append(
                    {"role": "assistant", "content": friendly,
                     "meta": {"error": True}})
                return

        sources = [dict(id=s.id, category=s.category, question=s.question,
                        answer=s.answer, similarity=float(s.similarity))
                   for s in getattr(rag, "sources", [])]
        meta = {
            "refusal": bool(rag.refusal), "grounded": bool(rag.grounded),
            "meta": bool(getattr(rag, "meta", False)),
            "provider": rag.llm_provider, "model": rag.llm_model,
            "retrieval_time": float(rag.retrieval_time),
            "generation_time": float(rag.generation_time),
            "sources": sources,
            "best_similarity": max((s["similarity"] for s in sources),
                                   default=0.0),
        }
        render_assistant_message(rag.answer, meta,
                                 st.session_state.settings["show_sources"],
                                 st.session_state.settings["min_similarity"],
                                 refusal_hint)
        st.session_state.messages.append(
            {"role": "assistant", "content": rag.answer, "meta": meta})


def render_chat_tab(pipeline) -> None:
    hint = refusal_hint_text(pipeline)  # topic hint shown below refusals
    st.session_state.setdefault(
        "messages",
        [{"role": "assistant", "content": _WELCOME, "meta": {"welcome": True}}])

    has_messages = len(st.session_state.messages) > 1
    export_col, json_col, clear_col, _ = st.columns([1.2, 1.2, 1.4, 3])
    export_col.download_button(
        "⬇ Export .md", conversation_markdown(st.session_state.messages),
        file_name="conversation.md", mime="text/markdown",
        disabled=not has_messages, use_container_width=True)
    json_col.download_button(
        "⬇ Export .json",
        json.dumps(st.session_state.messages, indent=2, ensure_ascii=False,
                   default=str),
        file_name="conversation.json", mime="application/json",
        disabled=not has_messages, use_container_width=True)
    clear_col.button("🗑 Clear conversation", on_click=_clear_chat,
                     disabled=not has_messages, use_container_width=True)
    st.divider()

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            render_assistant_message(
                m["content"], m.get("meta") or {},
                st.session_state.settings["show_sources"],
                st.session_state.settings["min_similarity"],
                hint)

    if pipeline is None:
        st.info("The RAG engine is unavailable (see the sidebar message). "
                "Once src/rag and the dataset are in place, chat works here.")
        return
    handle_prompt(pipeline, hint)


def _clear_chat() -> None:
    st.session_state.messages = []


# ---------------------------------------------------------------------------
# Evaluation tab
# ---------------------------------------------------------------------------
def render_evaluation_tab(pipeline) -> None:
    by_type = pd.Series([c.type for c in EVAL_CASES]).value_counts().to_dict()
    counts = ", ".join(f"**{n}** {t.replace('_', '-')}" for t, n in by_type.items())
    st.markdown(
        f"Runs {len(EVAL_CASES)} evaluation questions ({counts}) against the "
        "pipeline configured in the sidebar and scores grounded answers and "
        "refusals.")
    if resolve_provider(st.session_state.settings["provider"])[0] == "mock":
        st.caption("ℹ️ Running on **Mock** (offline extractive generation) — "
                   "retrieval and refusal behaviour are real; the final report "
                   "is re-run with Groq when a key is configured.")

    if st.button("▶ Run evaluation", type="primary", disabled=pipeline is None):
        progress = st.progress(0.0, text="Starting evaluation…")

        def on_progress(done: int, total: int) -> None:
            progress.progress(done / total, text=f"Evaluating case {done}/{total}…")

        started = time.perf_counter()
        results = run_cases(pipeline, progress_callback=on_progress)
        summary = summarize(results)
        s = st.session_state.settings
        report = build_report(
            results, summary, provider=s["provider"], model=s["model"],
            dataset=s["label"], top_k=s["top_k"],
            min_similarity=s["min_similarity"])
        st.session_state.eval_state = {"results": results, "summary": summary,
                                       "report": report}
        progress.progress(1.0,
                          text=f"Done in {time.perf_counter() - started:.1f}s ✔")

    state = st.session_state.get("eval_state")
    if not state:
        st.info("Press **Run evaluation** to test the chatbot on the built-in "
                "question set (factual, paraphrased and out-of-dataset cases).")
        return

    summary = state["summary"]
    m1, m2, m3, m4 = st.columns(4)
    m5, m6, m7, _ = st.columns(4)
    m1.metric("Overall accuracy", f"{summary['overall_accuracy']:.0%}")
    m2.metric("In-dataset accuracy", f"{summary['in_dataset_accuracy']:.0%}")
    m3.metric("Paraphrase accuracy", f"{summary['paraphrase_accuracy']:.0%}")
    m4.metric("Meta/scope accuracy", f"{summary['meta_accuracy']:.0%}")
    m5.metric("OOD refusal rate", f"{summary['refusal_accuracy']:.0%}")
    m6.metric("Mean best similarity", f"{summary['mean_best_similarity']:.2f}")
    m7.metric("Mean latency", f"{summary['mean_latency_s']:.2f}s")

    st.dataframe(pd.DataFrame(state["results"]).drop(columns=["actual", "grounded"]),
                 use_container_width=True, hide_index=True)
    st.download_button("⬇ Download test report (Markdown)", state["report"],
                       file_name="TEST_REPORT.md", mime="text/markdown")
    st.caption("Same format as `evaluation/TEST_REPORT.md`.")


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------
def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    st.set_page_config(page_title="RAG Dataset Chatbot", page_icon="🎓",
                       layout="wide")
    st.title("🎓 RAG Dataset Chatbot")
    st.caption("Answers **strictly from the supplied dataset** — if the answer "
               "isn't in the data, the bot refuses rather than hallucinate.")

    # Load the engine module first so a missing src/rag degrades gracefully.
    try:
        _, _, refusal_message, _ = load_rag_module()
    except Exception:  # noqa: BLE001 — engine missing; keep the UI usable
        refusal_message = REFUSAL_FALLBACK
        st.sidebar.error("RAG engine not found (`src/rag`). Chat and "
                         "evaluation stay disabled until it is available.")

    render_sidebar(dataset_handle(), refusal_message)
    engine = get_engine()

    if engine is not None:
        rows, index_size, embed_model = pipeline_stats(
            engine, st.session_state.settings)
        st.sidebar.subheader("📊 Index status")
        rows_col, idx_col = st.sidebar.columns(2)
        rows_col.metric("Dataset rows", rows)
        idx_col.metric("Index size", index_size)
        st.sidebar.caption(f"Embeddings: `{embed_model}`")

    chat_tab, eval_tab = st.tabs(["💬 Chat", "📊 Evaluation"])
    with chat_tab:
        render_chat_tab(engine)
    with eval_tab:
        render_evaluation_tab(engine)


if __name__ == "__main__":
    main()
