from __future__ import annotations

import pandas as pd

from src.scoring import compute_mastery_records


def test_mastery_score_rewards_recovery_after_incorrect_attempt() -> None:
    analyzed_df = pd.DataFrame(
        [
            {
                "student_id": "S001",
                "subject": "Math",
                "concept": "Fractions",
                "question_text": "Add 1/3 + 1/6.",
                "correct_answer": "1/2",
                "student_answer": "2/9",
                "is_correct": False,
                "timestamp": pd.Timestamp("2026-04-01T10:00:00Z"),
                "misconception_label": "Adds numerators and denominators directly",
                "misconception_explanation": "The student combined both parts directly.",
                "severity": "high",
                "confidence": 0.92,
                "teacher_action": "Review common denominators.",
            },
            {
                "student_id": "S001",
                "subject": "Math",
                "concept": "Fractions",
                "question_text": "Add 2/5 + 1/5.",
                "correct_answer": "3/5",
                "student_answer": "3/5",
                "is_correct": True,
                "timestamp": pd.Timestamp("2026-04-08T10:15:00Z"),
                "misconception_label": None,
                "misconception_explanation": None,
                "severity": None,
                "confidence": None,
                "teacher_action": None,
            },
        ]
    )

    records = compute_mastery_records(analyzed_df)

    assert len(records) == 1
    record = records[0]
    assert 50 < record.mastery_score <= 100
    assert record.correct_attempts == 1
    assert record.incorrect_attempts == 1
    assert record.trend_summary.startswith("Improving")
