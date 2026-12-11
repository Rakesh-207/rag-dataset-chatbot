"""Dataset loading, validation and cleaning.

Accepts a CSV or JSON FAQ dataset, validates the required columns and
applies a deterministic cleaning pass:

1. normalise text columns (trim whitespace, treat blank/NaN as missing),
2. drop rows missing ``question`` or ``answer``,
3. drop duplicate rows — first by identical ``question``+``answer`` content
   (catches re-numbered copies), then exact full-row duplicates.

Every drop is counted and reported through the logger so the cleaning step
has a visible effect in both CLI runs and notebooks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from .logging_util import get_logger

logger = get_logger("rag.data_loader")

#: Columns every dataset (built-in or uploaded) must provide.
REQUIRED_COLUMNS: tuple[str, ...] = ("id", "category", "question", "answer")

_SUPPORTED_EXTENSIONS: tuple[str, ...] = (".csv", ".json")


def read_raw_frame(path: str | Path) -> pd.DataFrame:
    """Read a dataset file without cleaning (format inferred by extension)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: '{path}'. Provide a CSV or JSON file with "
            f"columns {list(REQUIRED_COLUMNS)}."
        )
    extension = path.suffix.lower()
    if extension not in _SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported dataset format '{extension}' for '{path}'. "
            f"Supported formats: {', '.join(_SUPPORTED_EXTENSIONS)}."
        )
    if extension == ".csv":
        return pd.read_csv(path)
    return pd.read_json(path)


def _validate_columns(df: pd.DataFrame, origin: str) -> None:
    """Raise ``ValueError`` when required columns are missing."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset '{origin}' is missing required columns: {missing}. "
            f"Expected columns: {list(REQUIRED_COLUMNS)}."
        )


def _clean(df: pd.DataFrame, origin: str) -> pd.DataFrame:
    """Normalise, deduplicate and report dropped rows for ``df``."""
    raw_count = len(df)
    frame = df.loc[:, list(REQUIRED_COLUMNS)].copy()

    # 1) Normalise text: trim, treat blank strings as missing.
    for column in ("category", "question", "answer"):
        frame[column] = (
            frame[column]
            .fillna("")
            .astype(str)
            .str.strip()
            .replace("", pd.NA)
        )

    # Ids must be numeric so documents/chroma ids stay stable.
    ids = pd.to_numeric(frame["id"], errors="coerce")
    invalid_ids = int(ids.isna().sum())
    frame["id"] = ids
    if invalid_ids:
        frame = frame.dropna(subset=["id"])
        logger.info("%s: dropped %d row(s) with non-numeric id", origin, invalid_ids)

    # 2) Drop rows with missing question/answer.
    rows_before = len(frame)
    frame = frame.dropna(subset=["question", "answer"])
    dropped_incomplete = rows_before - len(frame)
    if dropped_incomplete:
        logger.info(
            "%s: dropped %d row(s) with missing question or answer", origin, dropped_incomplete
        )

    # 3) Drop duplicate content, then exact full-row duplicates.
    rows_before = len(frame)
    frame = frame.drop_duplicates(subset=["question", "answer"])
    dropped_content_dupes = rows_before - len(frame)
    if dropped_content_dupes:
        logger.info(
            "%s: dropped %d duplicate row(s) with identical question+answer",
            origin,
            dropped_content_dupes,
        )
    rows_before = len(frame)
    frame = frame.drop_duplicates(subset=list(REQUIRED_COLUMNS))
    dropped_exact_dupes = rows_before - len(frame)
    if dropped_exact_dupes:
        logger.info("%s: dropped %d exact duplicate row(s)", origin, dropped_exact_dupes)

    frame = frame.assign(id=frame["id"].astype(int)).reset_index(drop=True)
    logger.info("%s: %d raw row(s) -> %d clean row(s)", origin, raw_count, len(frame))
    return frame


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and clean an FAQ dataset from ``path`` (CSV or JSON).

    Returns a DataFrame with exactly the columns ``id`` (int), ``category``,
    ``question`` and ``answer`` (non-empty strings), duplicate-free.
    """
    path = Path(path)
    raw = read_raw_frame(path)
    _validate_columns(raw, origin=str(path))
    return _clean(raw, origin=str(path))


def records_to_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert uploaded records (list of dicts) into a clean dataset frame.

    When records carry no ``id`` field, sequential ids ``1..n`` are assigned.
    The same cleaning rules as :func:`load_dataset` are applied so uploaded
    data is safe to index.
    """
    if not records:
        raise ValueError("No records provided; uploaded dataset is empty.")
    frame = pd.DataFrame(list(records))
    if "id" not in frame.columns:
        frame = frame.assign(id=range(1, len(frame) + 1))
    _validate_columns(frame, origin="uploaded records")
    return _clean(frame, origin="uploaded records")
