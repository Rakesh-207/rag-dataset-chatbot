"""Tests for :mod:`src.rag.data_loader` — validation, cleaning, formats."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.rag.data_loader import (
    REQUIRED_COLUMNS,
    load_dataset,
    read_raw_frame,
    records_to_frame,
)

DIRTY_CSV = """id,category,question,answer
1,Hostel,What is the hostel fee?,The hostel fee is 85000 rupees per year for an AC room.
2,Library,What are the library timings?,The library is open 8 AM to 10 PM.
3,Fees,What is the mess fee?,""
4,Hostel,"",Rooms are cleaned every alternate day.
5,Governance,"  ","  "
1,Hostel,What is the hostel fee?,The hostel fee is 85000 rupees per year for an AC room.
9,Library,What are the library timings?,The library is open 8 AM to 10 PM.
"""


class TestLoadDataset:
    def test_cleaning_drops_dirty_rows(self, tmp_path) -> None:
        path = tmp_path / "dirty.csv"
        path.write_text(DIRTY_CSV, encoding="utf-8")

        df = load_dataset(path)
        # Rows dropped: 3 (empty answer), 4 (empty question), 5 (blank),
        # 9 (exact duplicate of 2). Row 1 duplicate kept once.
        assert len(df) == 2
        assert set(df["id"]) == {1, 2}
        assert df["id"].dtype == int
        assert df.loc[df["id"] == 1, "question"].item() == "What is the hostel fee?"

    def test_keeps_only_required_columns(self, tmp_path) -> None:
        path = tmp_path / "extra.csv"
        path.write_text(
            "id,category,question,answer,extra\n"
            '1,C,q?,a,"ignored"\n',
            encoding="utf-8",
        )
        df = load_dataset(path)
        assert list(df.columns) == list(REQUIRED_COLUMNS)

    def test_json_loading(self, tmp_path) -> None:
        path = tmp_path / "faq.json"
        records = [
            {"id": 1, "category": "Hostel", "question": "q1?", "answer": "a1"},
            {"id": 2, "category": "Library", "question": "q2?", "answer": "a2"},
            {"id": 3, "category": "Library", "question": "q2?", "answer": "a2"},  # dup content
        ]
        path.write_text(json.dumps(records), encoding="utf-8")
        df = load_dataset(path)
        assert len(df) == 2
        assert list(df.columns) == list(REQUIRED_COLUMNS)

    def test_missing_file_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="Dataset file not found"):
            load_dataset(tmp_path / "nope.csv")

    def test_unsupported_extension_raises(self, tmp_path) -> None:
        path = tmp_path / "faq.xlsx"
        path.write_text("nope", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported dataset format"):
            read_raw_frame(path)

    def test_missing_required_columns_raise(self, tmp_path) -> None:
        path = tmp_path / "bad.csv"
        path.write_text("question,answer\nq?,a\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing required columns"):
            load_dataset(path)


class TestRecordsToFrame:
    def test_assigns_sequential_ids_and_cleans(self) -> None:
        records = [
            {"category": "Hostel", "question": "q1?", "answer": "a1"},
            {"category": "Library", "question": "q2?", "answer": ""},
            {"category": "Library", "question": "q3?", "answer": "a3"},
        ]
        df = records_to_frame(records)
        assert len(df) == 2
        assert df["id"].tolist() == [1, 3]
        assert (df["answer"] != "").all()

    def test_respects_provided_ids(self) -> None:
        records = [{"id": 42, "category": "C", "question": "q?", "answer": "a"}]
        df = records_to_frame(records)
        assert df["id"].item() == 42

    def test_empty_records_raise(self) -> None:
        with pytest.raises(ValueError, match="No records provided"):
            records_to_frame([])

    def test_missing_columns_raise(self) -> None:
        with pytest.raises(ValueError, match="missing required columns"):
            records_to_frame([{"question": "q?", "answer": "a"}])


class TestReadRawFrame:
    def test_raw_frame_is_uncleaned(self, tmp_path) -> None:
        path = tmp_path / "dirty.csv"
        path.write_text(DIRTY_CSV, encoding="utf-8")
        raw = read_raw_frame(path)
        assert isinstance(raw, pd.DataFrame)
        assert len(raw) == 7  # dirty rows still present
