"""Deterministic meta/scope intent layer.

Answers questions ABOUT the dataset / the bot itself (scope, identity,
capability, greetings, thanks) purely from the cleaned DataFrame at runtime:
no LLM call, no network, no hardcoded facts — identical input yields
identical output forever.

Design decisions (approved plan, constraint 8/9):
* Patterns are **anchored to the whole normalized message** (lowercase,
  punctuation stripped, whitespace collapsed) — never substring searches.
  A message mixing a meta phrase with a fact question ("Hi, what is the
  hostel fee?") therefore falls through to the normal RAG path.
* Ambiguity resolves conservatively: borderline messages such as "Does the
  dataset include scholarship information?" or "What do you know about the
  hostel?" intentionally return ``None`` and go through retrieval.
* Greeting/thanks match only when the **whole** message (≤ 5 tokens after
  normalization) consists of words from a closed lexicon.
* All answer content is derived from ``data`` at call time — record count,
  category counts and the example questions (fixed rule: lowest-``id`` row
  of category "Hostel", then lowest-``id`` row of "Admissions").  Nothing is
  hardcoded, so the answers auto-adapt if the dataset changes.
* Meta answers never contain :data:`~src.rag.generator.REFUSAL_MESSAGE` or
  the phrase "could not find" — the graded refusal stays untouched for
  non-meta questions.
"""

from __future__ import annotations

import re

import pandas as pd


INTENT_SCOPE = "scope"  # what the dataset is about
INTENT_IDENTITY = "identity"  # who/what are you
INTENT_CAPABILITY = "capability"  # what can I ask / what do you know
INTENT_GREETING = "greeting"  # hi / hello / good morning (whole message)
INTENT_THANKS = "thanks"  # thanks / thank you (whole message)

# --- normalization ----------------------------------------------------------

_NON_WORD_RE = re.compile(r"[^\w\s]")
_APOSTROPHE_RE = re.compile(r"['’‘`]")
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation (apostrophes removed outright) and collapse whitespace."""
    text = _APOSTROPHE_RE.sub("", text.lower())
    text = _NON_WORD_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


# --- anchored patterns (whole-message regexes) ------------------------------

_SCOPE_PATTERNS = (
    r"^(?:what is|whats) (?:this|the) (?:data ?set|data) about$",
    r"^(?:what is|whats) this about$",
    r"^what topics does (?:this|the) (?:data ?set|data) cover$",
    r"^what topics are (?:covered|included) (?:in|by) (?:this|the) (?:data ?set|data)$",
    r"^what does (?:this|the) (?:data ?set|data) (?:contain|include|cover)$",
)

_IDENTITY_PATTERNS = (
    r"^who are you$",
    r"^what are you$",
    r"^(?:what is|whats) (?:this|the) (?:chat ?bot|bot)(?: (?:for|about))?$",
    r"^(?:what is|whats) your name$",
    r"^who (?:made|created|built|developed) you$",
)

_CAPABILITY_PATTERNS = (
    r"^what can i ask(?: you(?: about)?)?$",
    r"^what (?:kind of |type of |types of )?questions (?:can|do) you answer$",
    r"^what do you know(?: about)?$",
    r"^what should i ask(?: you)?(?: about)?$",
    r"^what can you do$",
    r"^what are your (?:capabilities|features)$",
    r"^help(?: me)?$",
    r"^how (?:can|could) you help(?: me)?(?: please)?$",
    r"^(?:can|could) you help(?: me)?(?: please)?$",
)

# Closed lexicons for greeting/thanks (whole message only, ≤ 5 tokens).
_GREETING_CORE = {"hi", "hello", "hey", "yo", "howdy", "greetings", "namaste"}
_GREETING_FILLER = {
    "good", "morning", "afternoon", "evening", "there", "all", "everyone",
    "folks", "team", "guys", "again",
}
_TIME_WORDS = {"morning", "afternoon", "evening"}
_THANKS_CORE = {"thanks", "thank", "thx", "tnx", "appreciate", "appreciated"}
_THANKS_FILLER = {"you", "ya", "a", "lot", "so", "much", "very", "many"}

# --- public API -------------------------------------------------------------


def meta_intent(question: str) -> str | None:
    """Classify a whole user message as one meta intent, or ``None``.

    Returns one of :data:`INTENT_SCOPE`, :data:`INTENT_IDENTITY`,
    :data:`INTENT_CAPABILITY`, :data:`INTENT_GREETING`,
    :data:`INTENT_THANKS` — or ``None`` when the message is not clearly meta
    (it then goes through the normal retrieval path).
    """
    if not question:
        return None
    normalized = _normalize(question)
    if not normalized:
        return None

    if any(re.match(pattern, normalized) for pattern in _SCOPE_PATTERNS):
        return INTENT_SCOPE
    if any(re.match(pattern, normalized) for pattern in _IDENTITY_PATTERNS):
        return INTENT_IDENTITY
    if any(re.match(pattern, normalized) for pattern in _CAPABILITY_PATTERNS):
        return INTENT_CAPABILITY
    if _is_lexicon_message(normalized, _GREETING_CORE, _GREETING_FILLER, _TIME_WORDS):
        return INTENT_GREETING
    if _is_lexicon_message(normalized, _THANKS_CORE, _THANKS_FILLER):
        return INTENT_THANKS
    return None


def _is_lexicon_message(
    normalized: str, core: set[str], filler: set[str], time_words: set[str] | None = None
) -> bool:
    """True when the whole message (≤ 5 tokens) is built from a closed lexicon.

    At least one core word must be present.  Without a core hit, "good
    morning"-style combos pass only when "good" AND a time word both appear
    ("good" alone stays conservatively unmatched).
    """
    tokens = normalized.split()
    if not tokens or len(tokens) > 5:
        return False
    unique = set(tokens)
    if not unique <= (core | filler):
        return False
    if unique & core:
        return True
    if time_words is not None and "good" in unique and unique & time_words:
        return True
    return False


def _categories_with_counts(data: pd.DataFrame) -> list[tuple[str, int]]:
    """Categories lowercased with row counts, sorted by count desc then name."""
    counts = data["category"].value_counts()
    return sorted(
        ((str(category).lower(), int(count)) for category, count in counts.items()),
        key=lambda item: (-item[1], item[0]),
    )


def _categories_plain(data: pd.DataFrame) -> list[str]:
    """Lowercased category names, alphabetically sorted (deterministic)."""
    return sorted({str(category).lower() for category in data["category"]})


def _example_questions(data: pd.DataFrame) -> list[str]:
    """Fixed deterministic rule: lowest-``id`` "Hostel" row, then "Admissions".

    Read from ``data`` — never hardcoded — so the examples auto-adapt when
    the dataset changes.
    """
    examples: list[str] = []
    for category in ("Hostel", "Admissions"):
        rows = data.loc[data["category"] == category].sort_values("id")
        if not rows.empty:
            examples.append(str(rows.iloc[0]["question"]))
    return examples


def _format_examples(examples: list[str]) -> str:
    if len(examples) >= 2:
        return f'"{examples[0]}" or "{examples[1]}"'
    if examples:
        return f'"{examples[0]}"'
    return ""


def build_meta_answer(question: str, intent: str, data: pd.DataFrame) -> str:
    """Deterministic answer for a meta intent, derived only from ``data``.

    ``question`` is accepted for signature stability (templates currently do
    not echo the raw message).  Every template states that the assistant
    answers strictly from the provided dataset, cites the record/category
    counts, lists the categories (with counts for scope), offers 1–2 example
    questions, and — for scope/capability — notes that anything not in the
    dataset gets the honest not-found reply.  The output never contains
    :data:`~src.rag.generator.REFUSAL_MESSAGE` nor the phrase "could not
    find".
    """
    records = len(data)
    counted = _categories_with_counts(data)
    plain = _categories_plain(data)
    counted_list = ", ".join(f"{name} ({count})" for name, count in counted)
    plain_list = ", ".join(plain)
    examples = _example_questions(data)
    example_text = _format_examples(examples)
    # Greeting/thanks end with exactly ONE example question (plan rule).
    single_example = _format_examples(examples[:1])

    if intent == INTENT_SCOPE:
        answer = (
            f"This assistant answers strictly from the provided dataset: a college FAQ "
            f"with {records} records across {len(counted)} categories — {counted_list}. "
            f"For example, you can ask {example_text}. "
            f"Anything not covered in the dataset gets an honest not-found reply."
        )
    elif intent == INTENT_IDENTITY:
        answer = (
            f"I am a retrieval-augmented (RAG) chatbot that answers strictly from the "
            f"provided dataset: a college FAQ with {records} records across "
            f"{len(counted)} categories — {plain_list}. "
            f"For example: {example_text}."
        )
    elif intent == INTENT_CAPABILITY:
        answer = (
            f"You can ask anything about this dataset: a college FAQ with {records} "
            f"records across {len(counted)} categories — {plain_list}. "
            f"I answer strictly from the provided dataset, so try, for example: {example_text}. "
            f"If something is not covered in the dataset, you will get an honest not-found reply."
        )
    elif intent == INTENT_GREETING:
        answer = (
            f"Hello! I answer strictly from a college FAQ dataset with {records} records "
            f"across {len(counted)} categories — try asking, for example: {single_example}."
        )
    elif intent == INTENT_THANKS:
        answer = (
            f"You are welcome! This assistant answers strictly from a college FAQ dataset "
            f"with {records} records across {len(counted)} categories — try asking, "
            f"for example: {single_example}."
        )
    else:
        raise ValueError(
            f"Unknown meta intent '{intent}'. "
            f"Expected one of: scope, identity, capability, greeting, thanks."
        )
    return answer


def build_refusal_hint(data: pd.DataFrame) -> str:
    """One-line topic hint for UIs to render below a refusal.

    Derived from ``data`` only; never contains the refusal string or the
    phrase "could not find".
    """
    categories = ", ".join(_categories_plain(data))
    return f"Try asking about topics in this dataset: {categories}."


__all__ = [
    "INTENT_SCOPE",
    "INTENT_IDENTITY",
    "INTENT_CAPABILITY",
    "INTENT_GREETING",
    "INTENT_THANKS",
    "meta_intent",
    "build_meta_answer",
    "build_refusal_hint",
]
