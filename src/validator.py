"""Validation and cleaning for student interaction logs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .schemas import RejectedRecord
from .utils import coerce_text, parse_bool


logger = logging.getLogger(__name__)

REQUIRED_FIELDS = [
    "student_id",
    "subject",
    "concept",
    "question_text",
    "correct_answer",
    "student_answer",
    "is_correct",
    "timestamp",
]


@dataclass(slots=True)
class ValidationOutput:
    """Container for cleaned and rejected rows."""

    clean_df: pd.DataFrame
    rejected_df: pd.DataFrame


def _missing_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in REQUIRED_FIELDS if column not in df.columns]


def validate_and_clean_logs(raw_df: pd.DataFrame) -> ValidationOutput:
    """Validate individual records and return clean and rejected data."""

    if raw_df.empty:
        logger.warning("Validation received an empty DataFrame.")
        empty_clean = pd.DataFrame(columns=REQUIRED_FIELDS)
        empty_rejected = pd.DataFrame(columns=["row_index", "reasons", "record"])
        return ValidationOutput(clean_df=empty_clean, rejected_df=empty_rejected)

    working_df = raw_df.copy()
    missing_columns = _missing_columns(working_df)
    if missing_columns:
        logger.warning("Input is missing expected columns: %s", ", ".join(missing_columns))
        for column in missing_columns:
            working_df[column] = pd.NA

    clean_rows: list[dict[str, Any]] = []
    rejected_rows: list[RejectedRecord] = []

    for row_index, row in working_df.iterrows():
        raw_record = {
            field: row[field] if field in working_df.columns else None
            for field in working_df.columns
        }
        reasons: list[str] = []

        student_id = coerce_text(row.get("student_id"))
        subject = coerce_text(row.get("subject"))
        concept = coerce_text(row.get("concept"))
        question_text = coerce_text(row.get("question_text"))
        correct_answer = coerce_text(row.get("correct_answer"))
        student_answer = coerce_text(row.get("student_answer"))
        is_correct = parse_bool(row.get("is_correct"))
        timestamp = pd.to_datetime(row.get("timestamp"), utc=True, errors="coerce")

        if not student_id:
            reasons.append("missing or empty student_id")
        if not subject:
            reasons.append("missing or empty subject")
        if not concept:
            reasons.append("missing or empty concept")
        if not question_text:
            reasons.append("missing or empty question_text")
        if not correct_answer:
            reasons.append("missing or empty correct_answer")
        if not student_answer:
            reasons.append("missing or empty student_answer")
        if is_correct is None:
            reasons.append("invalid is_correct value")
        if pd.isna(timestamp):
            reasons.append("invalid timestamp")

        if reasons:
            logger.warning("Rejected row %s: %s", row_index, "; ".join(reasons))
            rejected_rows.append(
                RejectedRecord(row_index=row_index, reasons=reasons, record=raw_record)
            )
            continue

        clean_rows.append(
            {
                "row_index": row_index,
                "student_id": student_id,
                "subject": subject,
                "concept": concept,
                "question_text": question_text,
                "correct_answer": correct_answer,
                "student_answer": student_answer,
                "is_correct": is_correct,
                "timestamp": timestamp,
            }
        )

    clean_df = pd.DataFrame(clean_rows)
    rejected_payload = [record.to_dict() for record in rejected_rows]
    rejected_df = pd.DataFrame(rejected_payload)

    if clean_df.empty:
        logger.warning("No valid rows remained after validation.")
        return ValidationOutput(clean_df=clean_df, rejected_df=rejected_df)

    duplicate_mask = clean_df.duplicated(
        subset=[
            "student_id",
            "subject",
            "concept",
            "question_text",
            "correct_answer",
            "student_answer",
            "is_correct",
            "timestamp",
        ],
        keep="first",
    )

    if duplicate_mask.any():
        duplicate_rows = clean_df.loc[duplicate_mask].copy()
        clean_df = clean_df.loc[~duplicate_mask].reset_index(drop=True)
        duplicate_rejections = [
            RejectedRecord(
                row_index=int(row["row_index"]),
                reasons=["duplicate record"],
                record=row.to_dict(),
            ).to_dict()
            for _, row in duplicate_rows.iterrows()
        ]
        logger.warning("Rejected %s duplicate rows.", len(duplicate_rejections))
        if rejected_df.empty:
            rejected_df = pd.DataFrame(duplicate_rejections)
        else:
            rejected_df = pd.concat(
                [rejected_df, pd.DataFrame(duplicate_rejections)],
                ignore_index=True,
            )

    clean_df = clean_df.sort_values("timestamp").reset_index(drop=True)
    logger.info(
        "Validation complete: %s valid rows, %s rejected rows.",
        len(clean_df),
        len(rejected_df),
    )
    return ValidationOutput(clean_df=clean_df, rejected_df=rejected_df)

