"""Teacher-facing report construction."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import pandas as pd

from .schemas import ClassConceptInsight, ConceptMastery
from .utils import timestamp_to_iso


def _build_student_section(mastery_records: list[ConceptMastery]) -> list[dict[str, Any]]:
    student_map: dict[str, dict[str, Any]] = {}
    for record in mastery_records:
        student_entry = student_map.setdefault(
            record.student_id,
            {"student_id": record.student_id, "concepts": []},
        )
        student_entry["concepts"].append(
            {
                "subject": record.subject,
                "concept": record.concept,
                "mastery_score": record.mastery_score,
                "total_attempts": record.total_attempts,
                "correct_attempts": record.correct_attempts,
                "incorrect_attempts": record.incorrect_attempts,
                "trend_summary": record.trend_summary,
                "identified_misconceptions": record.identified_misconceptions,
                "latest_activity": record.latest_activity,
            }
        )

    for student_entry in student_map.values():
        student_entry["concepts"].sort(key=lambda item: (item["subject"], item["concept"]))
    return sorted(student_map.values(), key=lambda item: item["student_id"])


def _build_class_overview(mastery_records: list[ConceptMastery]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[ConceptMastery]] = defaultdict(list)
    for record in mastery_records:
        grouped[(record.subject, record.concept)].append(record)

    overview: list[dict[str, Any]] = []
    for (subject, concept), records in sorted(grouped.items()):
        misconception_counter: Counter[str] = Counter()
        misconception_details: dict[str, dict[str, Any]] = {}

        for record in records:
            for misconception in record.identified_misconceptions:
                label = str(misconception["label"])
                misconception_counter[label] += 1
                misconception_details.setdefault(label, misconception)

        common_misconceptions = []
        for label, frequency in misconception_counter.most_common(3):
            detail = dict(misconception_details[label])
            detail["student_count"] = frequency
            common_misconceptions.append(detail)

        class_insight = ClassConceptInsight(
            subject=subject,
            concept=concept,
            average_mastery_score=round(
                sum(record.mastery_score for record in records) / len(records), 2
            ),
            students_tracked=len(records),
            students_needing_support=sorted(
                record.student_id for record in records if record.mastery_score < 60.0
            ),
            common_misconceptions=common_misconceptions,
        )
        overview.append(class_insight.to_dict())

    return overview


def build_teacher_report(
    *,
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    rejected_df: pd.DataFrame,
    analyzed_df: pd.DataFrame,
    mastery_records: list[ConceptMastery],
    prompt_strategy: str,
) -> dict[str, Any]:
    """Assemble the final teacher-facing JSON report."""

    analysis_source_counts = (
        analyzed_df.loc[~analyzed_df["is_correct"], "analysis_source"]
        .fillna("unknown")
        .value_counts()
        .to_dict()
        if not analyzed_df.empty and "analysis_source" in analyzed_df.columns
        else {}
    )

    report = {
        "generated_at": timestamp_to_iso(pd.Timestamp.utcnow()),
        "summary": {
            "total_rows_received": int(len(raw_df)),
            "valid_rows": int(len(clean_df)),
            "rejected_rows": int(len(rejected_df)),
            "students_tracked": int(clean_df["student_id"].nunique()) if not clean_df.empty else 0,
            "subjects_present": sorted(clean_df["subject"].unique().tolist())
            if not clean_df.empty
            else [],
            "incorrect_submissions_analyzed": int((~clean_df["is_correct"]).sum())
            if not clean_df.empty
            else 0,
            "prompt_strategy": prompt_strategy,
            "analysis_source_breakdown": analysis_source_counts,
        },
        "class_concept_overview": _build_class_overview(mastery_records),
        "students": _build_student_section(mastery_records),
        "rejected_rows": rejected_df.to_dict(orient="records") if not rejected_df.empty else [],
    }

    return report

