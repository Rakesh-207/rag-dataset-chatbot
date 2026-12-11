"""Tests for the deterministic meta/scope layer (:mod:`src.rag.meta`).

Covers (per plan TASK 1):
* ``meta_intent`` — every must-trigger row, case/punctuation variants, and
  every adversarial non-trigger (mixed meta+fact falls through).
* ``build_meta_answer`` — data-derived content, fixed example-question rule,
  determinism, sentence limits, never contains the refusal phrase.
* ``build_refusal_hint`` — contains all categories, one line, refusal-safe.
* Pipeline integration — meta path (no LLM, meta=True, sources=[]) and
  non-regression (fact questions unchanged; OOD controls refuse exactly).
"""

from __future__ import annotations

import re

import pandas as pd
import pytest

from src.rag import (
    INTENT_CAPABILITY,
    INTENT_GREETING,
    INTENT_IDENTITY,
    INTENT_SCOPE,
    INTENT_THANKS,
    REFUSAL_MESSAGE,
    RAGAnswer,
    build_meta_answer,
    build_refusal_hint,
    meta_intent,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

FORBIDDEN_PHRASES = (REFUSAL_MESSAGE, "could not find")


def assert_no_refusal_phrase(text: str) -> None:
    lowered = text.lower()
    for phrase in FORBIDDEN_PHRASES:
        assert phrase.lower() not in lowered, f"meta text must not contain {phrase!r}"


def unquoted_sentences(text: str) -> list[str]:
    """Sentence split ignoring quoted example questions (they end with '?')."""
    stripped = re.sub(r'"[^"]*"', "", text)
    return [part for part in re.split(r"[.!?]+(?:\s+|$)", stripped) if part.strip()]


def quoted_spans(text: str) -> list[str]:
    return re.findall(r'"([^"]+)"', text)


def synthetic_data() -> pd.DataFrame:
    """Small deterministic frame (no model needed) for unit tests."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "category": ["Admissions", "Hostel", "Hostel", "Library", "Hostel"],
            "question": [
                "How do I apply online?",
                "What is the hostel curfew?",
                "Is laundry available?",
                "What are the library timings?",
                "Is hot water available?",
            ],
            "answer": ["a1", "a2", "a3", "a4", "a5"],
        }
    )


# ---------------------------------------------------------------------------
# meta_intent — triggers
# ---------------------------------------------------------------------------

TRIGGERS: list[tuple[str, str]] = [
    # scope
    ("What is this dataset about?", INTENT_SCOPE),
    ("What is this data about?", INTENT_SCOPE),
    ("What topics does this dataset cover?", INTENT_SCOPE),
    ("What is this about?", INTENT_SCOPE),
    ("What's this dataset about?", INTENT_SCOPE),
    ("what is this dataset about", INTENT_SCOPE),
    ("WHAT IS THIS DATASET ABOUT?!", INTENT_SCOPE),
    ("What does this dataset contain?", INTENT_SCOPE),
    # identity
    ("Who are you?", INTENT_IDENTITY),
    ("What are you?", INTENT_IDENTITY),
    ("What is this chatbot?", INTENT_IDENTITY),
    ("What is this chatbot for?", INTENT_IDENTITY),
    ("What is this bot?", INTENT_IDENTITY),
    ("who are you", INTENT_IDENTITY),
    ("What is your name?", INTENT_IDENTITY),
    # capability
    ("What can I ask you?", INTENT_CAPABILITY),
    ("What kind of questions can you answer?", INTENT_CAPABILITY),
    ("What do you know?", INTENT_CAPABILITY),
    ("What do you know about?", INTENT_CAPABILITY),
    ("What should I ask?", INTENT_CAPABILITY),
    ("Help", INTENT_CAPABILITY),
    ("Help me", INTENT_CAPABILITY),
    ("HELP", INTENT_CAPABILITY),
    ("help me!", INTENT_CAPABILITY),
    ("What can you do?", INTENT_CAPABILITY),
    ("What are your capabilities?", INTENT_CAPABILITY),
    ("Can you help?", INTENT_CAPABILITY),
    # greeting
    ("Hi", INTENT_GREETING),
    ("Hello", INTENT_GREETING),
    ("Hey", INTENT_GREETING),
    ("Hi there", INTENT_GREETING),
    ("Yo", INTENT_GREETING),
    ("Howdy", INTENT_GREETING),
    ("Good morning", INTENT_GREETING),
    ("Good evening", INTENT_GREETING),
    ("Hi!!!", INTENT_GREETING),
    ("Good Morning!", INTENT_GREETING),
    ("hello there", INTENT_GREETING),
    ("Hello everyone good morning", INTENT_GREETING),
    # thanks
    ("Thanks", INTENT_THANKS),
    ("Thank you", INTENT_THANKS),
    ("Thanks a lot", INTENT_THANKS),
    ("Thank you so much", INTENT_THANKS),
    ("Thank you.", INTENT_THANKS),
]

NON_TRIGGERS: list[str] = [
    # mixed meta + fact must fall through
    "Hi, what is the hostel fee?",
    "Hello, when is the last date to apply?",
    "help me find the library timings",
    "Who are you, and what is the hostel fee?",
    # borderline shapes that must go through retrieval
    "Does the dataset include scholarship information?",
    "What do you know about the hostel?",
    # plain facts / OOD
    "What is the hostel fee?",
    "avg package",
    "Who won the FIFA World Cup 2022?",
    "What is the capital of France?",
    "How do I bake a chocolate cake?",
    "When are the semester exams?",
    "Tell me about placements",
    # empty / blank
    "",
    "   ",
]


@pytest.mark.parametrize(("question", "expected"), TRIGGERS)
def test_meta_intent_triggers(question: str, expected: str) -> None:
    assert meta_intent(question) == expected


@pytest.mark.parametrize("question", NON_TRIGGERS)
def test_meta_intent_non_triggers_fall_through(question: str) -> None:
    assert meta_intent(question) is None


# ---------------------------------------------------------------------------
# build_meta_answer — unit tests on a synthetic frame
# ---------------------------------------------------------------------------

class TestBuildMetaAnswerUnit:
    def test_scope_mentions_counts_categories_and_examples(self) -> None:
        data = synthetic_data()
        answer = build_meta_answer("What is this dataset about?", INTENT_SCOPE, data)
        assert "5 records" in answer
        assert "3 categories" in answer
        for category in ("admissions", "hostel", "library"):
            assert category in answer
        # counted list for scope
        assert "hostel (3)" in answer
        # fixed rule: lowest-id Hostel question, then lowest-id Admissions question
        assert '"What is the hostel curfew?"' in answer
        assert '"How do I apply online?"' in answer
        assert "strictly" in answer  # grounded-in-dataset statement
        assert "not-found" in answer or "not covered" in answer  # honesty note
        assert_no_refusal_phrase(answer)

    def test_greeting_is_two_sentences_ending_with_example(self) -> None:
        data = synthetic_data()
        answer = build_meta_answer("Hi", INTENT_GREETING, data)
        assert len(unquoted_sentences(answer)) <= 2
        assert "5 records" in answer and "3 categories" in answer
        spans = quoted_spans(answer)
        assert spans, "greeting must offer an example question"
        assert spans[-1] in set(data["question"])
        assert_no_refusal_phrase(answer)

    def test_thanks_is_two_sentences_ending_with_example(self) -> None:
        data = synthetic_data()
        answer = build_meta_answer("Thank you", INTENT_THANKS, data)
        assert len(unquoted_sentences(answer)) <= 2
        spans = quoted_spans(answer)
        assert spans and spans[-1] in set(data["question"])
        assert_no_refusal_phrase(answer)

    def test_identity_and_capability_mention_dataset_and_examples(self) -> None:
        data = synthetic_data()
        for intent in (INTENT_IDENTITY, INTENT_CAPABILITY):
            answer = build_meta_answer("Who are you?", intent, data)
            assert "5 records" in answer and "3 categories" in answer
            assert "strictly" in answer
            spans = quoted_spans(answer)
            assert spans and spans[-1] in set(data["question"])
            assert len(unquoted_sentences(answer)) <= 4
            assert_no_refusal_phrase(answer)

    def test_capability_includes_honesty_note(self) -> None:
        answer = build_meta_answer("What can I ask you?", INTENT_CAPABILITY, synthetic_data())
        assert "not-found" in answer or "not covered" in answer
        assert_no_refusal_phrase(answer)

    def test_deterministic_across_calls(self) -> None:
        data = synthetic_data()
        for intent in (INTENT_SCOPE, INTENT_IDENTITY, INTENT_CAPABILITY, INTENT_GREETING, INTENT_THANKS):
            first = build_meta_answer("q", intent, data)
            assert build_meta_answer("q", intent, data) == first

    def test_example_rule_reads_lowest_id_rows(self) -> None:
        data = synthetic_data()
        hostel_q = data.loc[data["category"] == "Hostel"].sort_values("id").iloc[0]["question"]
        admissions_q = data.loc[data["category"] == "Admissions"].sort_values("id").iloc[0]["question"]
        answer = build_meta_answer("q", INTENT_SCOPE, data)
        assert f'"{hostel_q}"' in answer and f'"{admissions_q}"' in answer

    def test_greeting_and_thanks_offer_exactly_one_example(self) -> None:
        data = synthetic_data()
        for intent in (INTENT_GREETING, INTENT_THANKS):
            answer = build_meta_answer("q", intent, data)
            spans = quoted_spans(answer)
            assert len(spans) == 1, "greeting/thanks must end with ONE example question"
            assert spans[0] in set(data["question"])

    def test_unknown_intent_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown meta intent"):
            build_meta_answer("q", "joke", synthetic_data())

    def test_never_contains_refusal_phrase_for_any_intent(self) -> None:
        data = synthetic_data()
        for intent in (INTENT_SCOPE, INTENT_IDENTITY, INTENT_CAPABILITY, INTENT_GREETING, INTENT_THANKS):
            assert_no_refusal_phrase(build_meta_answer("q", intent, data))


# ---------------------------------------------------------------------------
# build_refusal_hint
# ---------------------------------------------------------------------------

class TestBuildRefusalHint:
    def test_contains_all_categories_one_line(self) -> None:
        hint = build_refusal_hint(synthetic_data())
        assert "\n" not in hint
        for category in ("admissions", "hostel", "library"):
            assert category in hint
        assert_no_refusal_phrase(hint)

    def test_short_and_sentence_limited(self) -> None:
        hint = build_refusal_hint(synthetic_data())
        assert len(hint) < 400
        assert len(unquoted_sentences(hint)) <= 2


# ---------------------------------------------------------------------------
# pipeline integration (real data + real model via session fixture)
# ---------------------------------------------------------------------------

pytestmark_integration = pytest.mark.integration


@pytest.mark.integration
class TestPipelineMetaPath:
    @pytest.mark.parametrize(
        "question",
        ["What is this dataset about?", "What can I ask you?", "Hello", "Who are you?", "Thanks"],
    )
    def test_meta_questions_answered_without_llm(self, pipeline, question: str) -> None:
        result = pipeline.answer(question)
        assert isinstance(result, RAGAnswer)
        assert result.meta is True
        assert result.grounded is True
        assert result.refusal is False
        assert result.sources == []
        assert result.generation_time == 0.0  # no LLM call
        assert_no_refusal_phrase(result.answer)

    def test_meta_answer_is_deterministic_and_data_derived(self, pipeline) -> None:
        question = "What is this dataset about?"
        result = pipeline.answer(question)
        expected = build_meta_answer(question, INTENT_SCOPE, pipeline.data)
        assert result.answer == expected
        assert f"{len(pipeline.data)} records" in result.answer
        assert "10 categories" in result.answer
        for category in pipeline.data["category"].str.lower().unique():
            assert category in result.answer

    @pytest.mark.parametrize(
        "question",
        [
            "Who won the FIFA World Cup 2022?",
            "What is the capital of France?",
            "How do I bake a chocolate cake?",
        ],
    )
    def test_ood_controls_still_return_exact_refusal(self, pipeline, question: str) -> None:
        result = pipeline.answer(question)
        assert result.answer == REFUSAL_MESSAGE  # byte-exact
        assert result.refusal is True
        assert result.meta is False
        assert result.grounded is False

    def test_fact_question_path_unchanged(self, pipeline) -> None:
        result = pipeline.answer("What is the hostel fee?")
        assert result.meta is False
        assert result.grounded is True
        assert result.refusal is False
        assert result.sources, "fact path must still return sources"
        assert result.answer == result.sources[0].answer  # mock is extractive
        assert result.generation_time > 0.0 or result.retrieval_time > 0.0

    def test_rag_answer_meta_defaults_false(self) -> None:
        answer = RAGAnswer(
            question="q",
            answer="a",
            grounded=True,
            refusal=False,
            sources=[],
            llm_provider="mock",
            llm_model="m",
            retrieval_time=0.0,
            generation_time=0.0,
        )
        assert answer.meta is False
