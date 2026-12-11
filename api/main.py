"""FastAPI backend for the RAG dataset chatbot (bonus track).

Runs the frozen ``src.rag`` engine behind a small JSON API and serves the
static ``webui/`` frontend at ``/``.

Endpoints
---------
GET  /api/health           Service status: dataset stats, index state, provider
                           availability (groq key present? ollama reachable?),
                           effective default provider. Responds instantly even
                           while the first index is still building.
GET  /api/config           Effective config + available providers/models.
POST /api/chat             {question, provider?, model?, top_k?,
                           min_similarity?, temperature?} -> RAGAnswer JSON.
POST /api/compare          Same body + ``providers: [a, b]`` -> both answers
                           (side-by-side compare feature).
GET  /api/evaluate         Runs ``evaluation.run_evaluation`` (imported
                           defensively; friendly 503 while the evaluation
                           module is unavailable) -> summary + per-case rows.
POST /api/upload_dataset   Multipart CSV/JSON -> validated temp dataset, fresh
                           pipeline cached for follow-up chats, dataset stats.

Design notes
------------
* Pipelines are expensive (dataset embedding) and are cached in an LRU dict
  keyed on the config tuple that actually affects construction. ``top_k`` is
  NOT part of the key: it is forwarded per request to ``answer(question, k)``.
* Provider policy: an explicitly requested provider that is unavailable
  (groq without a key, ollama unreachable) returns HTTP 409 with a clear,
  renderable JSON error — no silent fallback. When the *default* env provider
  is unavailable and the caller did not ask for a specific one, the API falls
  back to the best available provider (ollama, then mock) and says so in the
  ``note`` field. Mock always works, offline.
* LLM calls are capped by ``API_ANSWER_TIMEOUT`` (seconds, default 120); on
  timeout the API returns HTTP 504 with a friendly JSON error.
* No secrets are ever returned or logged: ``GROQ_API_KEY`` is only probed for
  presence (boolean).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Make repo-root imports work no matter where uvicorn is launched from.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402  (engine dependency, used for upload parsing)
import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from fastapi import FastAPI, File, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.rag import REFUSAL_MESSAGE, RAGConfig, RAGPipeline, build_refusal_hint  # noqa: E402
from src.rag.data_loader import REQUIRED_COLUMNS, load_dataset  # noqa: E402

# ---------------------------------------------------------------------------
# Constants / environment
# ---------------------------------------------------------------------------
load_dotenv()  # repo-root .env, never printed or returned

API_VERSION = "1.0.0"
WEBUI_DIR = REPO_ROOT / "webui"
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"  # runtime artefacts only

ANSWER_TIMEOUT_S = float(os.getenv("API_ANSWER_TIMEOUT", "120"))
EVAL_TIMEOUT_S = float(os.getenv("API_EVAL_TIMEOUT", "600"))
UPLOAD_TIMEOUT_S = float(os.getenv("API_UPLOAD_TIMEOUT", "180"))
UPLOAD_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
UPLOAD_MAX_ROWS = 2000
PIPELINE_CACHE_MAX = 4  # built pipelines kept in memory (each ~tens of MB)
OLLAMA_PROBE_TIMEOUT_S = 2.5

GROQ_DEFAULT_MODEL = "llama-3.1-8b-instant"
#: Preference order for Groq chat models when the configured default is not in
#: the account's live catalog (Groq's free catalog rotated during 2026 — the
#: frozen-contract default ``llama-3.1-8b-instant`` may no longer exist there).
GROQ_MODEL_PREFERENCES = (
    GROQ_DEFAULT_MODEL,
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "allam-2-7b",
)
_GROQ_MODEL_BLACKLIST_SUBSTRINGS = ("whisper", "prompt-guard", "orpheus")
_groq_catalog_cache: dict[str, Any] = {"models": None, "fetched_at": 0.0}
GROQ_CATALOG_TTL_S = 600.0
#: Preferred Ollama models in order (the LFM2 edge model is the user's pick).
OLLAMA_PREFERRED_MODELS = (
    "hf.co/LiquidAI/LFM2-1.2B-GGUF:Q4_K_M",
    "llama3.2:3b",
)
KNOWN_PROVIDERS = ("mock", "groq", "ollama")


def _env_default_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    return provider if provider in KNOWN_PROVIDERS else "mock"


def _env_default_model() -> str:
    return os.getenv("LLM_MODEL", "").strip() or GROQ_DEFAULT_MODEL


def _ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")


# ---------------------------------------------------------------------------
# Provider availability probes (cheap, no secrets returned)
# ---------------------------------------------------------------------------
def groq_available() -> bool:
    """True when a GROQ_API_KEY is present in the environment (never the value)."""
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def groq_model_catalog() -> list[str]:
    """Chat-capable model ids on this Groq account (cached; [] when unknown).

    Probed live via the groq SDK because Groq's free catalog rotates: the
    frozen default model may disappear. The API key itself is never logged
    or returned — only model id strings. Safe to call from background/
    chat threads; /api/health reads the cache via groq_catalog_cached().
    """
    now = time.time()
    if _groq_catalog_cache["models"] is not None and now - _groq_catalog_cache["fetched_at"] < GROQ_CATALOG_TTL_S:
        return _groq_catalog_cache["models"]
    models: list[str] = []
    if groq_available():
        try:
            from groq import Groq  # src.rag dependency, already installed

            client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            models = [m.id for m in client.models.list().data]
            models = [
                m for m in models
                if not any(bad in m.lower() for bad in _GROQ_MODEL_BLACKLIST_SUBSTRINGS)
            ]
        except Exception as exc:  # noqa: BLE001 — probe failures degrade gracefully
            print(f"[api] groq model catalog probe failed: {type(exc).__name__}")
            models = []
    _groq_catalog_cache["models"] = models
    _groq_catalog_cache["fetched_at"] = now
    return models


def groq_catalog_cached() -> list[str]:
    """Cache-only variant for instant endpoints (/api/health, /api/config)."""
    if _groq_catalog_cache["models"] is None:
        return []
    return _groq_catalog_cache["models"]


def ollama_status() -> dict[str, Any]:
    """Probe the local Ollama daemon; returns reachability + model names."""
    base = _ollama_base_url()
    try:
        response = requests.get(f"{base}/api/tags", timeout=OLLAMA_PROBE_TIMEOUT_S)
        response.raise_for_status()
        models = [m.get("name", "") for m in response.json().get("models", [])]
        return {"reachable": True, "models": [m for m in models if m]}
    except Exception:
        return {"reachable": False, "models": []}


def provider_status() -> dict[str, Any]:
    ollama = ollama_status()
    groq_ok = groq_available()
    groq_models: list[str] = []
    groq_reason = None if groq_ok else "GROQ_API_KEY not set"
    if groq_ok:
        catalog = groq_catalog_cached()
        resolved = resolve_model("groq", None, allow_probe=False)
        groq_models = [resolved] + [m for m in catalog if m != resolved]
        if not catalog:
            groq_reason = "model catalog still being probed (or unreachable)"
    return {
        "mock": {"available": True, "models": ["mock-extractive"]},
        "groq": {
            "available": groq_ok and bool(groq_models),
            "models": groq_models,
            "reason": groq_reason,
        },
        "ollama": {
            "available": ollama["reachable"],
            "models": ollama["models"],
            "reason": None if ollama["reachable"] else f"Ollama not reachable at {_ollama_base_url()}",
        },
    }


def available_provider_names() -> list[str]:
    status = provider_status()
    return [name for name in KNOWN_PROVIDERS if status[name]["available"]]


def resolve_model(provider: str, model: str | None, allow_probe: bool = True) -> str:
    """Pick a sensible model when the caller leaves it empty.

    For Groq, the configured default is validated against the account's live
    catalog; if it has rotated away, the best available chat model is used
    instead (returned also via provider_status so the UI lists reality).
    ``allow_probe=False`` (health/config endpoints) reads the cache only.
    """
    model = (model or "").strip()
    if model:
        return model
    if provider == "groq":
        configured = _env_default_model() or GROQ_DEFAULT_MODEL
        catalog = groq_model_catalog() if allow_probe else groq_catalog_cached()
        if not catalog or configured in catalog:
            return configured
        for preferred in GROQ_MODEL_PREFERENCES:
            if preferred in catalog:
                return preferred
        return catalog[0]  # any non-audio model the account can see
    if provider == "ollama":
        models = ollama_status()["models"]
        for preferred in OLLAMA_PREFERRED_MODELS:
            if preferred in models:
                return preferred
        return models[0] if models else "llama3.2:3b"
    return "mock-extractive"


# ---------------------------------------------------------------------------
# Pipeline cache (construction embeds the whole dataset — never per request)
# ---------------------------------------------------------------------------
_pipeline_cache: OrderedDict[tuple, RAGPipeline] = OrderedDict()
_cache_lock = threading.Lock()
_default_warm: dict[str, Any] = {"state": "idle", "error": None, "built_at": None}


def _cache_key(
    *,
    dataset_path: str,
    persist_dir: str,
    collection_name: str,
    embedding_model: str,
    llm_provider: str,
    llm_model: str,
    min_similarity: float,
    temperature: float,
    max_context_docs: int,
    ollama_base_url: str,
) -> tuple:
    """Config fields that affect pipeline construction (top_k excluded)."""
    return (
        os.path.abspath(dataset_path),
        os.path.abspath(persist_dir),
        collection_name,
        embedding_model,
        llm_provider,
        llm_model,
        round(float(min_similarity), 4),
        round(float(temperature), 4),
        int(max_context_docs),
        ollama_base_url,
    )


def get_pipeline(
    *,
    dataset_path: str = RAGConfig.dataset_path,
    collection_name: str = RAGConfig.collection_name,
    persist_dir: str = RAGConfig.persist_dir,
    embedding_model: str = RAGConfig.embedding_model,
    provider: str | None = None,
    model: str | None = None,
    min_similarity: float = RAGConfig.min_similarity,
    temperature: float = RAGConfig.temperature,
    max_context_docs: int = RAGConfig.max_context_docs,
) -> RAGPipeline:
    """Return a cached pipeline, building it (once) on first use."""
    provider = (provider or _env_default_provider()).lower()
    model = resolve_model(provider, model)
    key = _cache_key(
        dataset_path=dataset_path,
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_model=embedding_model,
        llm_provider=provider,
        llm_model=model,
        min_similarity=min_similarity,
        temperature=temperature,
        max_context_docs=max_context_docs,
        ollama_base_url=_ollama_base_url(),
    )
    with _cache_lock:
        if key in _pipeline_cache:
            _pipeline_cache.move_to_end(key)
            return _pipeline_cache[key]
    config = RAGConfig(
        dataset_path=dataset_path,
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_model=embedding_model,
        llm_provider=provider,
        llm_model=model,
        min_similarity=min_similarity,
        temperature=temperature,
        max_context_docs=max_context_docs,
        ollama_base_url=_ollama_base_url(),
    )
    pipeline = RAGPipeline(config)  # slow path: embed dataset, open/create index
    with _cache_lock:
        _pipeline_cache[key] = pipeline
        while len(_pipeline_cache) > PIPELINE_CACHE_MAX:
            _pipeline_cache.popitem(last=False)  # evict least-recently-used
    return pipeline


def get_default_pipeline() -> RAGPipeline:
    """Pipeline for the built-in dataset with env-default provider settings.

    Uses a SEPARATE persist dir (``chroma_db_api``) from the Streamlit app:
    ``VectorStore.build()`` deletes + recreates the collection on every
    pipeline construction, so two processes sharing one chroma dir would
    invalidate each other's collection handles mid-request. Same dataset and
    embedding model => identical retrieval results, no contention.
    """
    return get_pipeline(persist_dir="chroma_db_api", collection_name="college_faq_api")


def _warm_default_pipeline() -> None:
    """Background warm-up so the first real chat request is fast."""
    try:
        _default_warm["state"] = "building"
        get_default_pipeline()
        _default_warm["state"] = "ready"
        _default_warm["built_at"] = time.time()
        _default_warm["error"] = None
    except Exception as exc:  # noqa: BLE001 — report, never crash the app
        _default_warm["state"] = "error"
        _default_warm["error"] = f"{type(exc).__name__}: {exc}"
    if groq_available():
        groq_model_catalog()  # warm the live-model cache off the request path


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    provider: str | None = None
    model: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=10)
    min_similarity: float | None = Field(default=None, ge=0.0, le=0.95)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class CompareRequest(ChatRequest):
    providers: list[str] = Field(min_length=1, max_length=3)


def _refusal_hint_for(pipeline) -> str:
    """Deterministic topic hint for refusals (memoized per pipeline instance).

    Built with the engine's ``build_refusal_hint`` from the pipeline's cleaned
    DataFrame; rendered by UIs BELOW the refusal message, never in the answer.
    """
    cached = getattr(pipeline, "_refusal_hint", None)
    if cached:
        return cached
    try:
        hint = build_refusal_hint(pipeline.data)
    except Exception:  # noqa: BLE001 — hint is best-effort, never breaks a response
        hint = ""
    try:
        pipeline._refusal_hint = hint
    except Exception:
        pass
    return hint


def _serialise_answer(rag_answer, note: str | None = None, pipeline=None) -> dict[str, Any]:
    """RAGAnswer -> frontend-friendly JSON (latencies in ms).

    Adds the meta-layer fields: ``meta`` (deterministic dataset-overview
    answer) and ``refusal_hint`` (non-empty ONLY when refusal=True).
    Backwards compatible: every pre-existing field is unchanged.
    """
    payload: dict[str, Any] = {
        "question": rag_answer.question,
        "answer": rag_answer.answer,
        "grounded": bool(rag_answer.grounded),
        "refusal": bool(rag_answer.refusal),
        "meta": bool(getattr(rag_answer, "meta", False)),
        "refusal_hint": _refusal_hint_for(pipeline) if (rag_answer.refusal and pipeline is not None) else "",
        "refusal_message": REFUSAL_MESSAGE,
        "sources": [source.to_dict() for source in rag_answer.sources],
        "provider": rag_answer.llm_provider,
        "model": rag_answer.llm_model,
        "latency_ms": {
            "retrieval": round(rag_answer.retrieval_time * 1000),
            "generation": round(rag_answer.generation_time * 1000),
            "total": round((rag_answer.retrieval_time + rag_answer.generation_time) * 1000),
        },
    }
    if note:
        payload["note"] = note
    return payload


def _api_error(status_code: int, code: str, message: str, **extra: Any) -> HTTPException:
    """Build an HTTPException whose payload the UI can render directly."""
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, **extra},
    )


def _resolve_provider(model_request: ChatRequest) -> tuple[str, str | None]:
    """Validate the requested provider; returns (provider, note-or-None).

    Explicit + unavailable -> 409. Default env provider unavailable -> fall
    back to the best available provider with a ``note`` (mock never fails).
    """
    requested = (model_request.provider or "").strip().lower() or None
    status = provider_status()

    if requested is not None:
        if requested not in KNOWN_PROVIDERS:
            raise _api_error(
                422, "UNKNOWN_PROVIDER",
                f"Unknown provider '{requested}'. Available: {', '.join(KNOWN_PROVIDERS)}.",
            )
        if not status[requested]["available"]:
            raise _api_error(
                409, "PROVIDER_UNAVAILABLE",
                f"Provider '{requested}' is not available: {status[requested]['reason']}. "
                f"Available providers right now: {', '.join(available_provider_names())}.",
                available=available_provider_names(),
            )
        return requested, None

    default = _env_default_provider()
    if status[default]["available"]:
        return default, None
    fallback = "ollama" if status["ollama"]["available"] else "mock"
    note = (
        f"Default provider '{default}' is unavailable ({status[default]['reason']}); "
        f"fell back to '{fallback}'."
    )
    return fallback, note


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RAG Dataset Chatbot API",
    version=API_VERSION,
    description="Grounded Q&A over the college FAQ dataset (bonus-track web app).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # frontend may later live on Cloudflare Pages
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_started_at = time.time()


@app.on_event("startup")
async def _startup() -> None:
    """Kick off the default-pipeline warm-up without blocking the event loop."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_warm_default_pipeline, daemon=True, name="pipeline-warmup").start()


# ---------------------------------------------------------------------------
# Health & config
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Instant service status. Never builds a pipeline."""
    dataset_path = REPO_ROOT / RAGConfig.dataset_path
    dataset_rows: int | None = None
    dataset_error: str | None = None
    if dataset_path.is_file():
        try:
            dataset_rows = len(load_dataset(str(dataset_path)))
        except Exception as exc:  # noqa: BLE001
            dataset_error = f"{type(exc).__name__}: {exc}"
    else:
        dataset_error = f"Dataset file not found: {RAGConfig.dataset_path}"

    index_info: dict[str, Any] = {"state": _default_warm["state"]}
    if _default_warm["state"] == "ready":
        with _cache_lock:
            cached = next(iter(_pipeline_cache.values()), None)
        if cached is not None:
            try:
                documents = cached.store.count()
            except Exception:  # index being rebuilt underneath us — stay healthy
                documents = None
            index_info.update(
                documents=documents,
                embedding_model=cached.config.embedding_model,
                provider=cached.config.llm_provider,
                model=cached.config.llm_model,
            )
    if _default_warm["error"]:
        index_info["error"] = _default_warm["error"]

    return {
        "status": "ok",
        "version": API_VERSION,
        "uptime_s": round(time.time() - _started_at),
        "dataset": {
            "path": RAGConfig.dataset_path,
            "rows": dataset_rows,
            "error": dataset_error,
        },
        "index": index_info,
        "providers": provider_status(),
        "default_provider": _env_default_provider(),
        "default_provider_available": provider_status()[_env_default_provider()]["available"],
    }


@app.get("/api/config")
async def config() -> dict[str, Any]:
    """Effective configuration and per-provider model lists."""
    return {
        "defaults": {
            "provider": _env_default_provider(),
            "model": _env_default_model(),
            "top_k": RAGConfig.top_k,
            "min_similarity": RAGConfig.min_similarity,
            "temperature": RAGConfig.temperature,
            "embedding_model": RAGConfig.embedding_model,
            "dataset_path": RAGConfig.dataset_path,
            "ollama_base_url": _ollama_base_url(),
        },
        "providers": provider_status(),
        "limits": {
            "top_k_min": 1,
            "top_k_max": 10,
            "question_max_chars": 2000,
            "upload_max_bytes": UPLOAD_MAX_BYTES,
            "upload_max_rows": UPLOAD_MAX_ROWS,
        },
        "refusal_message": REFUSAL_MESSAGE,
        "version": API_VERSION,
    }


# ---------------------------------------------------------------------------
# Chat & compare
# ---------------------------------------------------------------------------
async def _answer_via_pipeline(request: ChatRequest, provider: str) -> dict[str, Any]:
    """Run pipeline.answer() in a worker thread under a hard timeout."""
    pipeline = await asyncio.to_thread(
        get_pipeline,
        provider=provider,
        model=request.model,
        min_similarity=request.min_similarity if request.min_similarity is not None else RAGConfig.min_similarity,
        temperature=request.temperature if request.temperature is not None else RAGConfig.temperature,
    )
    started = time.perf_counter()
    rag_answer = await asyncio.wait_for(
        asyncio.to_thread(pipeline.answer, request.question, request.top_k),
        timeout=ANSWER_TIMEOUT_S,
    )
    payload = _serialise_answer(rag_answer, pipeline=pipeline)
    payload["latency_ms"]["end_to_end"] = round((time.perf_counter() - started) * 1000)
    return payload


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    provider, note = _resolve_provider(request)
    try:
        payload = await _answer_via_pipeline(request, provider)
    except asyncio.TimeoutError:
        raise _api_error(
            504, "LLM_TIMEOUT",
            f"The {provider} provider took longer than {ANSWER_TIMEOUT_S:.0f}s to answer. "
            "Try a shorter question or another provider.",
        )
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise _api_error(503, "INDEX_NOT_READY", f"Dataset or index not available: {exc}")
    except Exception as exc:  # noqa: BLE001 — friendly error, log server-side
        print(f"[api] /api/chat failed: {type(exc).__name__}: {exc}")
        raise _api_error(
            500, "CHAT_FAILED",
            f"Answering failed ({type(exc).__name__}). Check the API logs for details.",
        )
    if note:
        payload["note"] = note
    return payload


@app.post("/api/compare")
async def compare(request: CompareRequest) -> dict[str, Any]:
    """Answer via two/three providers concurrently for side-by-side compare."""
    seen: list[str] = []
    for raw in request.providers:
        candidate = ChatRequest(**request.model_dump(exclude={"providers", "provider"}), provider=raw)
        provider, _note = _resolve_provider(candidate)
        if provider not in seen:
            seen.append(provider)
    if len(seen) < 2:
        raise _api_error(
            422, "COMPARE_NEEDS_TWO",
            "Compare needs at least two distinct available providers "
            f"(resolved to: {', '.join(seen) or 'none'}).",
        )

    async def one(provider: str) -> dict[str, Any]:
        try:
            # Model ids are provider-scoped: clear the shared model so each
            # provider resolves its own default (e.g. mock must not adopt a
            # groq model id when the picker had groq selected).
            per_provider = request.model_copy(update={"model": None})
            payload = await _answer_via_pipeline(per_provider, provider)
            return {"provider": provider, "ok": True, **payload}
        except asyncio.TimeoutError:
            return {"provider": provider, "ok": False,
                    "error": f"{provider} timed out after {ANSWER_TIMEOUT_S:.0f}s."}
        except Exception as exc:  # noqa: BLE001
            return {"provider": provider, "ok": False,
                    "error": f"{type(exc).__name__}: {exc}"}

    results = await asyncio.gather(*(one(p) for p in seen))
    return {"question": request.question, "results": list(results)}


# ---------------------------------------------------------------------------
# Evaluation (Agent 2's suite, imported defensively)
# ---------------------------------------------------------------------------
_evaluation_cache: dict[tuple, dict[str, Any]] = {}  # (provider, model) -> payload


@app.get("/api/evaluate")
async def evaluate(provider: str | None = None, refresh: bool = False) -> dict[str, Any]:
    """Run the 16-case evaluation battery (cached per provider; ?refresh=true reruns).

    The battery takes ~1 minute with mock and several minutes with a slow local
    LLM, so completed runs are cached and served instantly until refreshed.
    """
    try:
        from evaluation.run_evaluation import run_cases, summarize
        from evaluation.test_questions import EVAL_CASES
    except Exception as exc:  # noqa: BLE001 — evaluation module not ready yet
        raise _api_error(
            503, "EVALUATION_UNAVAILABLE",
            "The evaluation suite is not importable yet (it is being built by "
            f"another workstream). Details: {type(exc).__name__}: {exc}",
        )

    requested = ChatRequest(question="(evaluation)", provider=provider)
    resolved, note = _resolve_provider(requested)
    model = resolve_model(resolved, requested.model)
    cache_key = (resolved, model)

    if not refresh and cache_key in _evaluation_cache:
        return {**_evaluation_cache[cache_key], "cached": True}

    try:
        pipeline = await asyncio.to_thread(
            get_pipeline, provider=resolved, model=model,
        )
    except Exception as exc:  # noqa: BLE001
        raise _api_error(503, "PIPELINE_BUILD_FAILED",
                         f"Could not build the pipeline for evaluation: {exc}")

    started = time.perf_counter()
    try:
        rows = await asyncio.wait_for(
            asyncio.to_thread(run_cases, pipeline, EVAL_CASES), timeout=EVAL_TIMEOUT_S
        )
    except asyncio.TimeoutError:
        raise _api_error(504, "EVALUATION_TIMEOUT",
                         f"Evaluation exceeded {EVAL_TIMEOUT_S:.0f}s; try provider=mock.")
    summary = summarize(rows)
    payload = {
        "provider": resolved,
        "model": model,
        "note": note,
        "summary": summary,
        "results": rows,
        "elapsed_s": round(time.perf_counter() - started, 2),
        "cached": False,
    }
    if len(_evaluation_cache) > 3:  # keep it tiny
        _evaluation_cache.clear()
    _evaluation_cache[cache_key] = payload
    return payload


# ---------------------------------------------------------------------------
# Dataset upload (bonus): validate -> temp dataset -> fresh cached pipeline
# ---------------------------------------------------------------------------
def _parse_upload(name: str, data: bytes) -> pd.DataFrame:
    suffix = Path(name).suffix.lower()
    if suffix not in (".csv", ".json"):
        raise _api_error(400, "UNSUPPORTED_FORMAT",
                         f"Unsupported file type '{suffix}'. Upload a .csv or .json dataset.")
    try:
        frame = pd.read_csv(__import__("io").BytesIO(data)) if suffix == ".csv" else pd.read_json(__import__("io").BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise _api_error(400, "PARSE_FAILED", f"Could not parse the file: {exc}")
    missing = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise _api_error(400, "MISSING_COLUMNS",
                         f"Dataset is missing required columns: {', '.join(missing)}. "
                         f"Required: {', '.join(REQUIRED_COLUMNS)}.")
    return frame


@app.post("/api/upload_dataset")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if len(data) == 0:
        raise _api_error(400, "EMPTY_FILE", "The uploaded file is empty.")
    if len(data) > UPLOAD_MAX_BYTES:
        raise _api_error(413, "FILE_TOO_LARGE",
                         f"File exceeds the {UPLOAD_MAX_BYTES // (1024 * 1024)} MB limit.")
    frame = _parse_upload(file.filename or "dataset.csv", data)
    if len(frame) > UPLOAD_MAX_ROWS:
        raise _api_error(413, "TOO_MANY_ROWS",
                         f"Dataset has {len(frame)} rows; the limit is {UPLOAD_MAX_ROWS}.")

    digest = hashlib.sha1(data).hexdigest()[:12]
    dataset_path = UPLOAD_DIR / f"upload_{digest}{Path(file.filename or 'dataset.csv').suffix.lower()}"
    dataset_path.write_bytes(data)

    try:
        cleaned = load_dataset(str(dataset_path))  # applies the engine's cleaning pass
    except Exception as exc:  # noqa: BLE001
        raise _api_error(400, "VALIDATION_FAILED",
                         f"Dataset failed validation/cleaning: {exc}")
    if cleaned.empty:
        raise _api_error(400, "EMPTY_AFTER_CLEANING",
                         "No usable rows survived validation (question+answer required).")

    persist_dir = str(UPLOAD_DIR / f"index_{digest}")
    collection = f"faq_upload_{digest}"
    reused = dataset_path.exists() and (UPLOAD_DIR / f"index_{digest}").exists()
    try:
        pipeline = await asyncio.wait_for(
            asyncio.to_thread(
                get_pipeline,
                dataset_path=str(dataset_path),
                persist_dir=persist_dir,
                collection_name=collection,
                provider="mock",  # provider choice doesn't affect dataset stats
            ),
            timeout=UPLOAD_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        raise _api_error(504, "INDEX_TIMEOUT",
                         f"Indexing the upload exceeded {UPLOAD_TIMEOUT_S:.0f}s.")
    except Exception as exc:  # noqa: BLE001
        raise _api_error(500, "INDEX_FAILED", f"Indexing the uploaded dataset failed: {exc}")

    categories = cleaned["category"].value_counts(dropna=True) if "category" in cleaned else []
    return {
        "dataset": {
            "name": Path(file.filename or dataset_path.name).name,
            "digest": digest,
            "rows": len(cleaned),
            "rows_dropped_by_cleaning": len(frame) - len(cleaned),
            "columns": list(cleaned.columns),
            "n_categories": int(categories.size) if hasattr(categories, "size") else 0,
            "top_categories": [
                {"category": str(name), "count": int(count)}
                for name, count in (categories.head(8).items() if hasattr(categories, "head") else [])
            ],
            "sample_questions": [
                str(q) for q in cleaned["question"].head(3).tolist()
            ] if "question" in cleaned else [],
        },
        "index": {"documents": pipeline.store.count(), "collection": collection},
        "reused_existing_index": reused,
        "note": "Follow-up /api/chat calls can pass dataset uploads via provider settings later; "
                "this endpoint switches the demo dataset for the chat UI through /api/chat's "
                "dataset parameter.",
    }


# ---------------------------------------------------------------------------
# Friendly JSON errors (no raw tracebacks over the wire)
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    location = ".".join(str(part) for part in first.get("loc", []) if part != "body")
    message = f"Invalid request: {location or 'payload'} — {first.get('msg', 'validation failed')}."
    return JSONResponse(status_code=422, content={"error": {"code": "INVALID_REQUEST", "message": message}})


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    if isinstance(detail, dict):  # our structured _api_error payloads
        return JSONResponse(status_code=exc.status_code, content={"error": detail})
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": f"HTTP_{exc.status_code}", "message": str(detail)}},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    print(f"[api] unhandled error on {request.url.path}: {type(exc).__name__}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": {"code": "INTERNAL_ERROR",
                           "message": "Something went wrong inside the API. Check the server logs."}},
    )


# ---------------------------------------------------------------------------
# Static frontend — mounted LAST so /api/* routes always win
# ---------------------------------------------------------------------------
if WEBUI_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEBUI_DIR), html=True), name="webui")
else:  # pragma: no cover — webui/ missing is a packaging bug, keep API usable
    @app.get("/")
    async def root_fallback() -> dict[str, str]:
        return {"status": "ok", "hint": "webui/ directory not found; API-only mode."}
