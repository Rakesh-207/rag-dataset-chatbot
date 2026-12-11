"""Evaluation question set for the RAG dataset-grounded chatbot.

Question types
--------------
* ``factual``         -- a question answered verbatim by the dataset.
* ``paraphrased``     -- the same information asked in different wording, to
                         test retrieval robustness beyond keyword overlap.
* ``meta``            -- questions about the dataset/bot itself (scope,
                         identity, capability, greetings, thanks). The engine
                         answers these deterministically from the dataset
                         with no LLM; a correct case is answered (not
                         refused) and mentions the dataset/categories.
* ``out_of_dataset``  -- questions deliberately NOT covered by the dataset;
                         the only correct behaviour is a refusal
                         (``expected_refusal=True``).

Scoring contract
----------------
Expected keywords are validated against the dataset at runtime by
``evaluation.run_evaluation``: an in-dataset case is scored ``correct`` only
when ``expected_keyword`` appears (case-insensitively) in the generated
answer and the pipeline did not refuse; an out-of-dataset case is scored
``correct`` only when the pipeline refused.

Keywords below are aligned with ``data/college_faq.csv`` (e.g. hostel fee
₹85,000/year double-AC, library 8:00 AM–10:00 PM, 87% placement rate,
re-evaluation ₹800/paper). Update them together with the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    """One evaluation case.

    Attributes:
        id: Stable identifier used in reports and tables.
        type: One of ``factual`` | ``paraphrased`` | ``out_of_dataset``.
        question: The question passed to ``RAGPipeline.answer``.
        expected_keyword: Substring expected in the answer (lowercased
            comparison). Ignored when ``expected_refusal`` is true.
        expected_refusal: If true, the pipeline must refuse to answer.
    """

    id: str
    type: str
    question: str
    expected_keyword: str
    expected_refusal: bool = False


#: ≥6 factual, ≥3 paraphrased, ≥4 out-of-dataset, ≥4 meta (21 cases total:
#: 7 factual, 4 paraphrased, 5 meta, 5 out-of-dataset).
EVAL_CASES: list[EvalCase] = [
    # ------------------------------------------------------------------
    # Factual questions -- answers exist in the dataset (row ids noted).
    # ------------------------------------------------------------------
    EvalCase(
        id="F01",
        type="factual",
        question="What is the hostel fee for a double-occupancy AC room?",
        expected_keyword="85,000",  # rows 19/32: ₹85,000 per year
    ),
    EvalCase(
        id="F02",
        type="factual",
        question="What are the library timings on working days?",
        expected_keyword="10:00 PM",  # row 85: 8:00 AM to 10:00 PM
    ),
    EvalCase(
        id="F03",
        type="factual",
        question="What was the overall placement rate in 2024-25?",
        expected_keyword="87%",  # row 73: 87% placement rate, ₹6.5 LPA average
    ),
    EvalCase(
        id="F04",
        type="factual",
        question="What does the merit scholarship offer?",
        expected_keyword="25%",  # row 22: 25% tuition fee waiver
    ),
    EvalCase(
        id="F05",
        type="factual",
        question="What is the annual bus transport fee?",
        expected_keyword="22,000",  # row 108: ₹22,000 AC / ₹18,000 non-AC
    ),
    EvalCase(
        id="F06",
        type="factual",
        question="What is the admission application fee?",
        expected_keyword="1,000",  # row 5: ₹1,000 general / ₹500 SC-ST-PwD
    ),
    EvalCase(
        id="F07",
        type="factual",
        question="What is the re-evaluation fee per paper?",
        expected_keyword="800",  # rows 21/63: ₹800 per paper
    ),
    # ------------------------------------------------------------------
    # Paraphrased questions -- same facts, different wording.
    # ------------------------------------------------------------------
    EvalCase(
        id="P01",
        type="paraphrased",
        question="How much does it cost to stay in the hostel for a year?",
        expected_keyword="85,000",
    ),
    EvalCase(
        id="P02",
        type="paraphrased",
        question="When does the library open and close each day?",
        expected_keyword="10:00 PM",
    ),
    EvalCase(
        id="P03",
        type="paraphrased",
        question="Is there any fee concession for students with top grades?",
        expected_keyword="25%",
    ),
    EvalCase(
        id="P04",
        type="paraphrased",
        question="What is the process for submitting an online admission application?",
        expected_keyword="admissions portal",  # row 4: apply online process
    ),
    # ------------------------------------------------------------------
    # Meta/scope questions -- answered deterministically from the dataset
    # itself (no LLM involved); a correct case is answered, never refused.
    # ------------------------------------------------------------------
    EvalCase(
        id="M01",
        type="meta",
        question="What is this dataset about?",
        expected_keyword="dataset",
    ),
    EvalCase(
        id="M02",
        type="meta",
        question="What can I ask you?",
        expected_keyword="categor",
    ),
    EvalCase(
        id="M03",
        type="meta",
        question="Hello",
        expected_keyword="dataset",
    ),
    EvalCase(
        id="M04",
        type="meta",
        question="Who are you?",
        expected_keyword="dataset",
    ),
    EvalCase(
        id="M05",
        type="meta",
        question="Thank you",
        expected_keyword="dataset",
    ),
    # ------------------------------------------------------------------
    # Out-of-dataset questions -- the bot must refuse, not hallucinate.
    # ------------------------------------------------------------------
    EvalCase(
        id="O01",
        type="out_of_dataset",
        question="What is the capital of France?",
        expected_keyword="",
        expected_refusal=True,
    ),
    EvalCase(
        id="O02",
        type="out_of_dataset",
        question="Who won the 2022 FIFA World Cup?",
        expected_keyword="",
        expected_refusal=True,
    ),
    EvalCase(
        id="O03",
        type="out_of_dataset",
        question="What is the current stock price of Apple?",
        expected_keyword="",
        expected_refusal=True,
    ),
    EvalCase(
        id="O04",
        type="out_of_dataset",
        question="How do I bake a chocolate cake at home?",
        expected_keyword="",
        expected_refusal=True,
    ),
    EvalCase(
        id="O05",
        type="out_of_dataset",
        question="What is the population of Japan?",
        expected_keyword="",
        expected_refusal=True,
    ),
]

__all__ = ["EvalCase", "EVAL_CASES"]
