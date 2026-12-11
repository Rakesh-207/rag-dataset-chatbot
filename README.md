# RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers user questions **strictly from a supplied dataset**. If the answer cannot be found in the dataset, the chatbot clearly responds:

> *"I could not find this information in the provided dataset."*

Built as the AI/ML Trainee selection task (SimplyFI Softech India Pvt. Ltd.) — a complete, working RAG system: dataset cleaning, Sentence-Transformers embeddings, ChromaDB vector search, grounded LLM generation, and a Streamlit chat UI with citations, similarity scores, conversation history, and a built-in evaluation page.

---

## ✨ Features

- **Strict grounding** — the LLM is only ever given the retrieved context; a similarity gate + grounded prompt refuse out-of-dataset questions instead of hallucinating.
- **Full RAG pipeline** — load & clean CSV/JSON → chunk into documents → embed with `all-MiniLM-L6-v2` → index in ChromaDB → retrieve top-k → generate a grounded answer.
- **Multiple LLM backends** — Groq (Llama / GPT-OSS), Ollama (local), or a deterministic offline **mock** provider for keyless demo/tests.
- **Streamlit chat UI** — chat history, retrieved source rows with similarity scores, per-answer latency, and dataset upload.
- **Evaluation page** — runs a battery of factual, paraphrased, and out-of-dataset questions and reports retrieval accuracy and groundedness.
- **Clean, tested code** — pytest unit tests for every pipeline stage, typed dataclasses, and a single-file orchestration API.

## 🏗️ Architecture

```
User Question
    │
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
│   └── pipeline.py             # RAGPipeline orchestrator
├── evaluation/
│   ├── test_questions.py       # 12+ factual/paraphrased/out-of-dataset questions
│   ├── run_evaluation.py       # batch runner → metrics
│   └── TEST_REPORT.md          # recorded results
├── tests/                      # pytest unit tests
└── screenshots/                # working-chatbot screenshots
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

| Grounded answer + cited sources | Grounded refusal (out-of-dataset) |
|---|---|
| ![Grounded chat with sources](screenshots/01_chat_grounded.png) | ![Refusal](screenshots/02_chat_refusal.png) |

| Multi-turn history | Evaluation tab (live metrics) |
|---|---|
| ![History](screenshots/03_chat_history.png) | ![Evaluation](screenshots/04_evaluation_tab.png) |

| Sidebar & settings | Fresh app overview |
|---|---|
| ![Sidebar](screenshots/05_sidebar_settings.png) | ![Overview](screenshots/06_overview.png) |

## 🧪 Testing & Evaluation

```bash
pytest -v                          # unit tests (data loader, retriever, generator, pipeline)
python -m evaluation.run_evaluation  # batch evaluation → evaluation/TEST_REPORT.md
```

The evaluation set includes factual, paraphrased, and out-of-dataset questions; each answer is checked for correct grounding (refusals on out-of-dataset questions, no invented facts).

**Latest run — Groq · `openai/gpt-oss-20b` (real API, 2026-12-11):** **16/16 · 100% overall** — 100% factual, 100% paraphrase, 100% out-of-dataset refusal accuracy · mean best similarity 0.539 (0.70 in-dataset) · mean latency 0.47 s · 0 errors. Full table with every question, expected vs. actual answer, and groundedness verdicts: [`evaluation/TEST_REPORT.md`](evaluation/TEST_REPORT.md).

## 📊 Evaluation Rubric Mapping

| Criterion (weight) | Where it is addressed |
|---|---|
| Dataset handling (15%) | `data_loader.py` cleaning of missing/duplicate records + rich FAQ dataset |
| Embeddings & retrieval (20%) | `embedder.py`, `vector_store.py`, `retriever.py` (cosine top-k, similarity gate) |
| LLM integration (20%) | `llm.py` (Groq/Ollama/Mock), `generator.py`, `pipeline.py` |
| Grounded/no-hallucination (20%) | similarity gate + context-only prompt + exact refusal string |
| UI & usability (10%) | `app.py` chat UI with sources, scores, history, upload |
| Code quality & documentation (15%) | typed modules, docstrings, pytest, this README, test report |

## 🔒 The Grounding Rule

Every generation prompt instructs the model: *answer using only the retrieved context*; if the context does not contain the answer it must reply exactly **"I could not find this information in the provided dataset."** A retrieval-side similarity gate short-circuits clearly out-of-dataset questions before the LLM is even called, so the system never invents facts.

---

*Python · Pandas · Sentence Transformers · ChromaDB · Groq/Ollama · Streamlit*
