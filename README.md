# RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers user questions **strictly from a supplied dataset**. If the answer cannot be found in the dataset, the chatbot clearly responds:

> *"I could not find this information in the provided dataset."*

Built as the AI/ML Trainee selection task (SimplyFI Softech India Pvt. Ltd.) — a complete, working RAG system: dataset cleaning, Sentence-Transformers embeddings, ChromaDB vector search, grounded LLM generation, and a Streamlit chat UI with citations, similarity scores, conversation history, and a built-in evaluation page.

**🌐 Live demo (deployed on a VPS behind a Cloudflare tunnel):** [rag.sometunnel.online](https://rag.sometunnel.online) — modern web app · [streamlit.sometunnel.online](https://streamlit.sometunnel.online) — Streamlit app

---

## ✨ Features

- **Strict grounding** — the LLM is only ever given the retrieved context; a similarity gate + grounded prompt refuse out-of-dataset questions instead of hallucinating.
- **Dataset-scope answers (deterministic)** — questions *about the dataset* ("What is this dataset about?", "What can I ask you?", greetings) are answered from the data itself — record counts, categories, real example questions — with **no LLM call**, so they cannot hallucinate by construction. Fact questions outside the dataset still get the byte-exact refusal, now with a UI-level topic hint so users know what they *can* ask.
- **Full RAG pipeline** — load & clean CSV/JSON → chunk into documents → embed with `all-MiniLM-L6-v2` → index in ChromaDB → retrieve top-k → generate a grounded answer.
- **Multiple LLM backends** — Groq (GPT-OSS, default `openai/gpt-oss-20b`), Ollama (self-hosted), or a deterministic offline **mock** provider for keyless demo/tests.
- **Streamlit chat UI** — chat history, retrieved source rows with similarity scores, per-answer latency, and dataset upload.
- **Evaluation page** — runs a battery of factual, paraphrased, meta/scope, and out-of-dataset questions and reports retrieval accuracy and groundedness.
- **Clean, tested code** — pytest unit tests for every pipeline stage, typed dataclasses, and a single-file orchestration API.
- **Bonus: deployed modern web app** — FastAPI backend + framework-free dark web UI with a ChatGPT-style model picker (live grouped catalog), one-click new chat, side-by-side LLM compare mode, live provider status, and an in-browser evaluation page — one-command VPS deploy behind Cloudflare.
- **Bonus: multi-LLM routing** — Groq cloud models + self-hosted Ollama models (LFM2-1.2B edge / llama3.2:3b) + offline Mock, with per-provider latency surfaced in the UI.

## 🏗️ Architecture

```
User Question
    │
    ▼
Meta/scope intent check ("what is this dataset about?" / greetings
    │                       → deterministic answer from the data, no LLM)
    ▼
Embedding Model (sentence-transformers/all-MiniLM-L6-v2)
    │
    ▼
Vector Database (ChromaDB, cosine similarity)
    │
    ▼
Top-k Relevant Records (+ similarity gate)
    │
    ▼
LLM Prompt with Context (Groq / Ollama / Mock)
    │
    ▼
Grounded Answer ──► Streamlit UI (+ sources, scores, citations)
```

## 📁 Project Structure

```
rag-dataset-chatbot/
├── app.py                      # Streamlit chat application
├── requirements.txt            # Python dependencies
├── .env.example                # environment variable template
├── data/
│   └── college_faq.csv         # source dataset (college FAQ records)
├── src/rag/
│   ├── config.py               # RAGConfig dataclass (all knobs)
│   ├── data_loader.py          # CSV/JSON loading + cleaning (missing/duplicates)
│   ├── documents.py            # row → searchable text chunks
│   ├── embedder.py             # Sentence Transformers embeddings
│   ├── vector_store.py         # ChromaDB index (build/query/persist)
│   ├── retriever.py            # top-k retrieval + similarity gate
│   ├── llm.py                  # Groq / Ollama / Mock clients
│   ├── generator.py            # grounded prompt + answer synthesis
│   ├── meta.py                 # deterministic meta/scope intent layer (no LLM)
│   └── pipeline.py             # RAGPipeline orchestrator
├── evaluation/
│   ├── test_questions.py       # 21 factual/paraphrased/meta/out-of-dataset questions
│   ├── run_evaluation.py       # batch runner → metrics
│   └── TEST_REPORT.md          # recorded results (real Groq run)
├── tests/                      # pytest unit tests (149)
├── screenshots/                # working-chatbot screenshots
├── api/                        # bonus: FastAPI backend (chat/compare/evaluate/upload/health)
├── webui/                      # bonus: modern web UI (static, no build step)
└── deploy/                     # bonus: one-command VPS deploy + systemd units + tunnel guide
```

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/Rakesh-207/rag-dataset-chatbot.git
cd rag-dataset-chatbot

# 2. (Optional but recommended) create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure (optional — works offline with the mock LLM)
cp .env.example .env            # add your GROQ_API_KEY here for a live LLM

# 5. Run the chatbot
streamlit run app.py
```

The app opens at `http://localhost:8501`. Pick your LLM in the sidebar:

| Provider | Needs | Notes |
|---|---|---|
| **Mock** (default fallback) | nothing | deterministic, offline demo |
| **Groq** | `GROQ_API_KEY` | fast open-weight models — default `openai/gpt-oss-20b` |
| **Ollama** | local Ollama daemon | fully local — e.g. `hf.co/LiquidAI/LFM2-1.2B-GGUF:Q4_K_M` (edge LFM2) or `llama3.2` |

## ⚙️ Configuration

Everything is controlled by `RAGConfig` (see `src/rag/config.py`): dataset path, embedding model, `top_k`, similarity threshold, LLM provider/model, and temperature. The Streamlit sidebar exposes the common knobs (LLM, top-k, show sources).

## 📸 Screenshots

**Streamlit app:**

| Grounded answer + cited sources | Grounded refusal + 💡 topic hint |
|---|---|
| ![Grounded chat with sources](screenshots/01_chat_grounded.png) | ![Refusal](screenshots/02_chat_refusal.png) |

| Dataset-scope answer — deterministic, no LLM | Multi-turn history |
|---|---|
| ![Scope answer](screenshots/13_scope_answer.png) | ![History](screenshots/03_chat_history.png) |

| Evaluation tab (live metrics) |  |
|---|---|
| ![Evaluation](screenshots/04_evaluation_tab.png) |  |

| Sidebar: provider + model picker | Fresh app overview |
|---|---|
| ![Sidebar](screenshots/05_sidebar_settings.png) | ![Overview](screenshots/06_overview.png) |

**Modern web app** (live at [rag.sometunnel.online](https://rag.sometunnel.online)):

| Overview — model picker in header | Grounded answer + sources |
|---|---|
| ![Modern overview](screenshots/07_modern_overview.png) | ![Modern chat](screenshots/08_modern_chat_grounded.png) |

| Model picker (grouped live catalog) | Grounded refusal + topic hint |
|---|---|
| ![Model picker](screenshots/09_modern_model_picker.png) | ![Modern refusal](screenshots/10_modern_refusal.png) |

| Dataset-scope answer + overview badge | Compare mode (two LLMs side-by-side) |
|---|---|
| ![Modern scope answer](screenshots/14_modern_scope.png) | ![Compare](screenshots/11_modern_compare.png) |

| Evaluation tab (live run) |  |
|---|---|
| ![Modern evaluation](screenshots/12_modern_evaluation.png) |  |

## 🌐 Live Deployment (bonus track)

The same engine powers a second frontend: a modern web app served by a FastAPI backend.

- **Backend** — `api/main.py`: `/api/chat`, `/api/compare` (two LLMs side-by-side), `/api/evaluate`, `/api/upload_dataset`, `/api/health` (instant, probes live provider availability).
- **Frontend** — `webui/`, a framework-free dark SPA: typing shimmer, grounded/refusal badges, similarity-bar sources with row-id citations, settings drawer, compare mode, evaluation tab. No build step, no node.
- **LLM routing** — Groq (default `openai/gpt-oss-20b`) + self-hosted Ollama (LFM2-1.2B edge model / llama3.2:3b) + offline Mock; availability is probed live and per-stage latency is shown per answer.
- **Deploy** — `bash deploy/deploy_vps.sh` (rsync + uv + systemd) starts `rag-api` (web app, port 8020) and `rag-streamlit` (this project's Streamlit app, port 8502) on the host. A dedicated, locally-managed Cloudflare tunnel (`deploy/cloudflared/`) publishes both apps — created with the account origin certificate, no dashboard required.
- **Live right now** — modern web app: **https://rag.sometunnel.online** · Streamlit app: **https://streamlit.sometunnel.online**. Verified end-to-end through the public URL: Groq (`openai/gpt-oss-20b`) grounded answers in under a second, exact refusals on out-of-dataset questions, and self-hosted Ollama models selectable in the UI.

Verified on the deploy host (ARM VPS): mock answers ~117 ms, Groq answers < 1 s, out-of-dataset questions refused at the retrieval gate in ~146 ms — the LLM is never even called — and self-hosted LFM2-1.2B answers fully grounded.

## 🧪 Testing & Evaluation

```bash
pytest -v                          # unit tests (data loader, retriever, generator, pipeline)
python -m evaluation.run_evaluation  # batch evaluation → evaluation/TEST_REPORT.md
```

The evaluation set includes factual, paraphrased, meta/scope, and out-of-dataset questions; each answer is checked for correct grounding (refusals on out-of-dataset questions, no invented facts).

**Latest run — Groq · `openai/gpt-oss-20b` (real API, 2026-12-11):** **21/21 · 100% overall** — 100% factual (7), 100% paraphrase (4), 100% meta/scope (5), 100% out-of-dataset refusal (5) · mean best similarity 0.410 · mean latency 0.38 s (meta ≈ 0.01 s) · 0 errors. Full table with every question, expected vs. actual answer, and groundedness verdicts: [`evaluation/TEST_REPORT.md`](evaluation/TEST_REPORT.md).

*Transparency: retrieval, refusals, and meta/scope answers are deterministic (100% in every run — meta answers involve no LLM at all); generation runs at temperature 0.1, so an occasional re-run scores 20/21 when a factually-correct answer is paraphrased without the exact expected keyword — the harness normalizes typographic quirks, and grounding failures are reported as failures, never masked. One transient anomaly (a single empty-retrieval refusal, never reproduced) is honestly logged inside the report and now triggers a server-side warning if it ever recurs.*

## 📊 Evaluation Rubric Mapping

| Criterion (weight) | Where it is addressed |
|---|---|
| Dataset handling (15%) | `data_loader.py` cleaning of missing/duplicate records + rich FAQ dataset |
| Embeddings & retrieval (20%) | `embedder.py`, `vector_store.py`, `retriever.py` (cosine top-k, similarity gate) |
| LLM integration (20%) | `llm.py` (Groq/Ollama/Mock), `generator.py`, `pipeline.py` |
| Grounded/no-hallucination (20%) | similarity gate + context-only prompt + exact refusal string + deterministic data-derived meta layer |
| UI & usability (10%) | `app.py` chat UI with sources, scores, history, upload |
| Code quality & documentation (15%) | typed modules, docstrings, pytest, this README, test report |

## 🔒 The Grounding Rule

Every generation prompt instructs the model: *answer using only the retrieved context*; if the context does not contain the answer it must reply exactly **"I could not find this information in the provided dataset."** A retrieval-side similarity gate short-circuits clearly out-of-dataset questions before the LLM is even called, so the system never invents facts.

**Where the refusal applies — a deliberate design decision.** The assignment's refusal rule covers answers that *cannot be found in the dataset*. Questions *about the dataset itself* — "What is this dataset about?", "What can I ask you?", greetings — are answered by a deterministic meta layer (`src/rag/meta.py`) computed from the cleaned data at runtime: record count, category list, and example questions read straight from the CSV. No LLM call, no outside knowledge, nothing invented, identical output on every run. Every fact question whose answer is not in the dataset still receives the byte-exact refusal, unchanged — and when the bot refuses, both UIs show a small topic hint *below* the refusal (rendered by the UI layer, never appended to the answer string) so users know what they can ask.

---

*Python · Pandas · Sentence Transformers · ChromaDB · Groq/Ollama · Streamlit*
