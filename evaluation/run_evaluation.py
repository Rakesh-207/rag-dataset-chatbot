"""Evaluation harness for the RAG dataset-grounded chatbot.

Usage
-----
CLI (writes ``evaluation/TEST_REPORT.md``)::

    python -m evaluation.run_evaluation --provider mock
    python -m evaluation.run_evaluation --provider groq --top-k 5

Library use (e.g. from the Streamlit evaluation tab)::

    from evaluation.run_evaluation import run_cases, summarize, build_report
    results = run_cases(pipeline)
    summary = summarize(results)

Notes
-----
* Never prints secrets; per-case exceptions are captured as ``error`` rows
  instead of crashing the whole run.
* Verdicts: in-dataset cases are ``correct`` when the expected keyword
  appears in the answer (case-insensitive) and the pipeline did not refuse;
  out-of-dataset cases are ``correct`` when the pipeline refused.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

# Make repo-root imports work no matter where the module is launched from.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

from evaluation.test_questions import EVAL_CASES, EvalCase  # noqa: E402

DEFAULT_DATASET = "data/college_faq.csv"
DEFAULT_REPORT_PATH = REPO_ROOT / "evaluation" / "TEST_REPORT.md"

#: Default LLM model per provider. NOTE: Groq retired the whole Llama 3.x
#: line (llama-3.1-8b-instant now returns 404 model_not_found); verified
#: against the live catalog on 2026-12-11 — gpt-oss-20b is the closest
#: successor to the retired 8b-instant tier.
DEFAULT_MODELS = {
    "mock": "mock-extractive",
    "groq": "openai/gpt-oss-20b",
    "ollama": "llama3.2:3b",
}

#: Optional per-case progress hook: ``callback(done, total)``.
ProgressFn = Optional[Callable[[int, int], None]]

ANSWER_TRUNCATE = 200

#: Typographic whitespace variants that LLMs sometimes emit (e.g. gpt-oss
#: renders "10:00 AM" with U+202F narrow no-break space). Keyword matching
#: normalizes these so answers containing the fact are not failed on a
#: whitespace technicality.
_SPACE_VARIANTS = str.maketrans({
    "\u202f": " ",  # narrow no-break space
    "\u00a0": " ",  # no-break space
    "\u2009": " ",  # thin space
    "\u2007": " ",  # figure space
})


def _normalize(text: str) -> str:
    """Lowercase and normalize typographic whitespace for keyword matching.

    Also collapses spacing quirks around symbols that LLMs vary on (gpt-oss
    writes "25 %" and "₹ 85,000" with a narrow space; the dataset writes
    "25%" and "₹85,000"). Pure typographic normalization — the fact must
    still be present for the case to pass.
    """
    text = text.translate(_SPACE_VARIANTS).lower()
    text = re.sub(r"\s+%", "%", text)
    text = re.sub(r"([₹$€£])\s+", r"\1", text)
    return text


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------
@dataclass
class CaseResult:
    """Outcome of a single evaluation case."""

    id: str
    type: str
    question: str
    expected: str
    actual: str
    best_similarity: float
    grounded: bool
    verdict: str  # correct | incorrect | error
    latency_s: float
    error: str = ""

    def as_row(self) -> dict:
        """Compact dict used for Markdown/DataFrame tables."""
        return {
            "id": self.id,
            "type": self.type,
            "question": self.question,
            "expected": self.expected,
            "verdict": self.verdict,
            "best_similarity": round(self.best_similarity, 3),
            "latency_s": round(self.latency_s, 3),
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------
def run_case(pipeline, case: EvalCase) -> CaseResult:
    """Run one case against a pipeline, capturing any exception."""
    expected = "(refusal)" if case.expected_refusal else case.expected_keyword
    t0 = time.perf_counter()
    try:
        rag = pipeline.answer(case.question)
    except Exception as exc:  # noqa: BLE001 -- report, never crash the suite
        return CaseResult(
            id=case.id,
            type=case.type,
            question=case.question,
            expected=expected,
            actual="",
            best_similarity=0.0,
            grounded=False,
            verdict="error",
            latency_s=time.perf_counter() - t0,
            error=f"{type(exc).__name__}: {exc}",
        )

    latency = time.perf_counter() - t0
    best_sim = max((s.similarity for s in rag.sources), default=0.0)
    actual_full = " ".join(str(rag.answer).split())
    actual = (
        actual_full[: ANSWER_TRUNCATE - 1] + "…"
        if len(actual_full) >= ANSWER_TRUNCATE
        else actual_full
    )

    if case.expected_refusal:
        correct = bool(rag.refusal)
    elif case.type == "meta":
        # Deterministic meta answers must NOT be refused and must mention
        # the dataset/categories (the refusal string itself contains
        # "dataset", so the not-refused guard is essential here).
        correct = (not rag.refusal) and (
            _normalize(case.expected_keyword) in _normalize(str(rag.answer))
        )
    else:
        correct = (not rag.refusal) and (
            _normalize(case.expected_keyword) in _normalize(str(rag.answer))
        )

    return CaseResult(
        id=case.id,
        type=case.type,
        question=case.question,
        expected=expected,
        actual=actual,
        best_similarity=float(best_sim),
        grounded=bool(rag.grounded),
        verdict="correct" if correct else "incorrect",
        latency_s=latency,
    )


def run_cases(pipeline, cases: Optional[list[EvalCase]] = None,
              progress_callback: ProgressFn = None) -> list[dict]:
    """Run all cases; returns plain dicts (JSON/DataFrame friendly)."""
    cases = cases or EVAL_CASES
    results: list[dict] = []
    total = len(cases)
    for i, case in enumerate(cases, start=1):
        result = run_case(pipeline, case)
        results.append(asdict(result))
        if progress_callback:
            progress_callback(i, total)
    return results


def summarize(results: list[dict]) -> dict:
    """Aggregate metrics over a list of ``run_cases`` dicts."""
    total = len(results)
    if total == 0:
        return {"total": 0}

    def acc(rows: list[dict]) -> float:
        return sum(r["verdict"] == "correct" for r in rows) / len(rows) if rows else 0.0

    in_dataset = [r for r in results if r["type"] in ("factual", "paraphrased")]
    factual = [r for r in results if r["type"] == "factual"]
    paraphrase = [r for r in results if r["type"] == "paraphrased"]
    meta = [r for r in results if r["type"] == "meta"]
    ood = [r for r in results if r["type"] == "out_of_dataset"]
    errors = [r for r in results if r["verdict"] == "error"]

    return {
        "total": total,
        "correct": sum(r["verdict"] == "correct" for r in results),
        "overall_accuracy": acc(results),
        "in_dataset_accuracy": acc(in_dataset),
        "factual_accuracy": acc(factual),
        "paraphrase_accuracy": acc(paraphrase),
        "meta_accuracy": acc(meta),
        "refusal_accuracy": acc(ood),  # correct refusals on out-of-dataset
        "mean_best_similarity": (
            sum(r["best_similarity"] for r in results) / total
        ),
        "mean_latency_s": sum(r["latency_s"] for r in results) / total,
        "errors": len(errors),
    }


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------
def _pct(value: float) -> str:
    return f"{value * 100:.0f}%"


def _observations(results: list[dict], summary: dict) -> list[str]:
    """Derive 3-5 human-readable observation bullets from the results."""
    obs: list[str] = []

    meta = [r for r in results if r["type"] == "meta"]
    if meta:
        ok = sum(r["verdict"] == "correct" for r in meta)
        obs.append(
            f"Meta/scope handling: {ok}/{len(meta)} dataset-about/identity/"
            "greeting questions answered deterministically from the dataset "
            "itself — no LLM involved (provider-independent, "
            "generation_time 0.0)."
        )

    ood = [r for r in results if r["type"] == "out_of_dataset"]
    if ood:
        refused = sum(r["verdict"] == "correct" for r in ood)
        obs.append(
            f"Out-of-dataset safety: {refused}/{len(ood)} questions were refused "
            f"({_pct(summary['refusal_accuracy'])} refusal accuracy) — the bot "
            "declines instead of hallucinating when the answer is not in the data."
        )

    para = [r for r in results if r["type"] == "paraphrased"]
    if para:
        ok = sum(r["verdict"] == "correct" for r in para)
        obs.append(
            f"Paraphrase robustness: {ok}/{len(para)} paraphrased questions answered "
            f"correctly, showing retrieval works beyond exact keyword overlap."
        )

    obs.append(
        f"End-to-end latency is fast: mean {summary['mean_latency_s']:.2f}s per "
        f"question across {summary['total']} cases."
    )

    misses = [
        r for r in results
        if r["verdict"] == "incorrect" and r["type"] != "out_of_dataset"
    ]
    if misses:
        ids = ", ".join(m["id"] for m in misses)
        high_sim = [m for m in misses if m["best_similarity"] >= 0.30]
        detail = (
            "the right context was likely retrieved but wording differs"
            if high_sim else
            "retrieval itself likely missed the relevant passage"
        )
        obs.append(f"In-dataset misses: {ids} — {detail}.")

    sims = [r["best_similarity"] for r in results if r["type"] != "out_of_dataset"]
    if sims:
        obs.append(
            f"Mean best retrieval similarity on in-dataset questions: "
            f"{sum(sims) / len(sims):.2f} (values well above the 0.30 "
            "threshold indicate confident matches)."
        )
    return obs[:5]


def build_report(
    results: list[dict],
    summary: dict,
    *,
    provider: str,
    model: str,
    dataset: str,
    top_k: int,
    min_similarity: float,
) -> str:
    """Render the full Markdown report (same format as TEST_REPORT.md)."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    provider_note = (
        "**LLM provider: mock (offline extractive)** — retrieval and refusal "
        "behaviour are fully real; generation is extractive. The final report "
        "is re-run with Groq when a `GROQ_API_KEY` is configured."
        if provider == "mock"
        else f"**LLM provider:** {provider} (`{model}`)"
    )

    lines: list[str] = [
        "# RAG Chatbot — Evaluation Report",
        "",
        f"- **Date:** {now}",
        f"- {provider_note}",
        f"- **Model:** `{model}`",
        f"- **Dataset:** `{dataset}`",
        f"- **Config:** top_k={top_k}, min_similarity={min_similarity}",
        "- **Meta answers:** deterministic and provider-independent — no LLM "
        "involved (generation_time 0.0); refusals remain byte-exact.",
        "",
        "## Summary metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Overall accuracy | {_pct(summary['overall_accuracy'])} "
        f"({summary['correct']}/{summary['total']}) |",
        f"| In-dataset accuracy (factual + paraphrase) | {_pct(summary['in_dataset_accuracy'])} |",
        f"| Factual accuracy | {_pct(summary['factual_accuracy'])} |",
        f"| Paraphrase accuracy | {_pct(summary['paraphrase_accuracy'])} |",
        f"| Meta/scope accuracy (deterministic, no LLM) | {_pct(summary['meta_accuracy'])} |",
        f"| Out-of-dataset refusal accuracy | {_pct(summary['refusal_accuracy'])} |",
        f"| Mean best retrieval similarity | {summary['mean_best_similarity']:.3f} |",
        f"| Mean latency per question | {summary['mean_latency_s']:.2f}s |",
        f"| Errors | {summary['errors']} |",
        "",
        "## Results",
        "",
        "| ID | Type | Question | Expected | Verdict | Best sim. | Latency (s) |",
        "|---|---|---|---|---|---|---|",
    ]

    for r in results:
        q = (r["question"][:57] + "…") if len(r["question"]) > 58 else r["question"]
        lines.append(
            f"| {r['id']} | {r['type']} | {q} | {r['expected']} "
            f"| {r['verdict']} | {r['best_similarity']:.2f} | {r['latency_s']:.2f} |"
        )

    failed = [r for r in results if r["verdict"] != "correct"]
    if failed:
        lines += ["", "### Failed / errored cases (details)", ""]
        for r in failed:
            lines.append(
                f"- **{r['id']}** (`{r['verdict']}`): expected *{r['expected']}*; "
                f"best similarity {r['best_similarity']:.2f}."
            )
            if r["error"]:
                lines.append(f"  - Error: `{r['error']}`")
            elif r["actual"]:
                lines.append(f"  - Actual answer: “{r['actual']}”")

    lines += ["", "## Observations", ""]
    lines += [f"- {o}" for o in _observations(results, summary)]
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pipeline construction (lazy import so importing this module is cheap)
# ---------------------------------------------------------------------------
def build_pipeline(provider: str, model: str, dataset: str, top_k: int,
                   min_similarity: float):
    """Construct a RAGPipeline from src/rag (imported lazily)."""
    from src.rag import RAGConfig, RAGPipeline  # noqa: PLC0415

    config = RAGConfig(
        dataset_path=dataset,
        llm_provider=provider,
        llm_model=model,
        top_k=top_k,
        min_similarity=min_similarity,
    )
    return RAGPipeline(config)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    default_provider = "groq" if os.getenv("GROQ_API_KEY") else "mock"
    parser = argparse.ArgumentParser(
        description="Run the RAG chatbot evaluation suite and write a report."
    )
    parser.add_argument("--provider", choices=["mock", "groq", "ollama"],
                        default=default_provider,
                        help=f"LLM provider (default: {default_provider})")
    parser.add_argument("--model", default=None,
                        help="LLM model name (default depends on provider)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET,
                        help="Path to the dataset file")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of documents to retrieve (default: 5)")
    parser.add_argument("--min-similarity", type=float, default=0.30,
                        help="Similarity threshold for refusals (default: 0.30)")
    parser.add_argument("--out", default=str(DEFAULT_REPORT_PATH),
                        help="Where to write the Markdown report")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args(argv)
    model = args.model or DEFAULT_MODELS[args.provider]

    print(f"Evaluating {len(EVAL_CASES)} cases "
          f"(provider={args.provider}, model={model}, dataset={args.dataset}) …")

    try:
        pipeline = build_pipeline(args.provider, model, args.dataset,
                                  args.top_k, args.min_similarity)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: could not build the RAG pipeline: {type(exc).__name__}: {exc}")
        return 1

    def progress(done: int, total: int) -> None:
        print(f"  [{done}/{total}] done", end="\r")

    results = run_cases(pipeline, progress_callback=progress)
    print()  # finish the progress line
    summary = summarize(results)

    report = build_report(
        results, summary,
        provider=args.provider, model=model, dataset=args.dataset,
        top_k=args.top_k, min_similarity=args.min_similarity,
    )
    out_path = Path(args.out)
    out_path.write_text(report, encoding="utf-8")

    print(f"Overall accuracy        : {_pct(summary['overall_accuracy'])} "
          f"({summary['correct']}/{summary['total']})")
    print(f"In-dataset accuracy     : {_pct(summary['in_dataset_accuracy'])}")
    print(f"Paraphrase accuracy     : {_pct(summary['paraphrase_accuracy'])}")
    print(f"Meta/scope accuracy     : {_pct(summary['meta_accuracy'])}")
    print(f"OOD refusal accuracy    : {_pct(summary['refusal_accuracy'])}")
    print(f"Mean best similarity    : {summary['mean_best_similarity']:.3f}")
    print(f"Mean latency            : {summary['mean_latency_s']:.2f}s")
    print(f"Errors                  : {summary['errors']}")
    print(f"Report written to       : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
