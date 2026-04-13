from __future__ import annotations

import pandas as pd

from src.validator import validate_and_clean_logs


def test_validator_rejects_invalid_rows_and_normalizes_booleans() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "student_id": "S001",
                "subject": "Math",
                "concept": "Fractions",
                "question_text": "Add 1/2 + 1/4.",
                "correct_answer": "3/4",
                "student_answer": "3/4",
                "is_correct": "yes",
                "timestamp": "2026-04-01T10:00:00Z",
            },
            {
                "student_id": "",
                "subject": "Math",
                "concept": "Fractions",
                "question_text": "",
                "correct_answer": "3/4",
                "student_answer": "2/6",
                "is_correct": "maybe",
                "timestamp": "bad-timestamp",
            },
        ]
    )

    result = validate_and_clean_logs(raw_df)

    assert len(result.clean_df) == 1
    assert len(result.rejected_df) == 1
    assert result.clean_df.iloc[0]["is_correct"] == True
    assert "invalid is_correct value" in result.rejected_df.iloc[0]["reasons"]
    assert "invalid timestamp" in result.rejected_df.iloc[0]["reasons"]


def test_validator_rejects_duplicate_rows() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "student_id": "S001",
                "subject": "Physics",
                "concept": "Kinematics",
                "question_text": "A cart travels 20 m in 4 s. What is its speed?",
                "correct_answer": "5 m/s",
                "student_answer": "80 m/s",
                "is_correct": False,
                "timestamp": "2026-04-02T09:00:00Z",
            },
            {
                "student_id": "S001",
                "subject": "Physics",
                "concept": "Kinematics",
                "question_text": "A cart travels 20 m in 4 s. What is its speed?",
                "correct_answer": "5 m/s",
                "student_answer": "80 m/s",
                "is_correct": False,
                "timestamp": "2026-04-02T09:00:00Z",
            },
        ]
    )

    result = validate_and_clean_logs(raw_df)

    assert len(result.clean_df) == 1
    assert len(result.rejected_df) == 1
    assert result.rejected_df.iloc[0]["reasons"] == ["duplicate record"]


def test_validator_rejects_rows_when_required_column_is_missing() -> None:
    raw_df = pd.DataFrame(
        [
            {
                "student_id": "S010",
                "subject": "Math",
                "concept": "Fractions",
                "correct_answer": "1/2",
                "student_answer": "2/9",
                "is_correct": False,
                "timestamp": "2026-04-01T10:00:00Z",
            }
        ]
    )

    result = validate_and_clean_logs(raw_df)

    assert result.clean_df.empty
    assert len(result.rejected_df) == 1
    assert "missing or empty question_text" in result.rejected_df.iloc[0]["reasons"]
