"""Concept mastery aggregation logic."""

from __future__ import annotations

import logging
from collections import OrderedDict

import pandas as pd

from .schemas import ConceptMastery
from .utils import timestamp_to_iso


logger = logging.getLogger(__name__)

SEVERITY_POINTS = {"low": 4.0, "medium": 9.0, "high": 16.0}


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _recency_weights(group: pd.DataFrame) -> pd.Series:
    latest_timestamp = group["timestamp"].max()
    day_deltas = (
        (latest_timestamp - group["timestamp"]).dt.total_seconds().div(86400.0)
    )
    return (1.0 / (1.0 + day_deltas / 14.0)).clip(lower=0.55)


def _trend_summary(group: pd.DataFrame) -> str:
    outcomes = group["is_correct"].astype(int).tolist()
    total_attempts = len(outcomes)

    if total_attempts == 1:
        return "Single data point; trend is not established yet."
    if all(outcomes):
        return "Consistently correct across recorded attempts."
    if not any(outcomes):
        return "Persistent misconception pattern with no successful recovery yet."

    recent_window = outcomes[-2:]
    prior_window = outcomes[:-2] if total_attempts > 2 else outcomes[:-1]
    recent_rate = sum(recent_window) / len(recent_window)
    prior_rate = sum(prior_window) / len(prior_window) if prior_window else 0.0

    if recent_rate - prior_rate >= 0.5:
        return "Improving recently; the latest attempts are stronger than earlier ones."
    if prior_rate - recent_rate >= 0.5:
        return "Recent performance slipped compared with earlier attempts."
    if outcomes[-1] == 1:
        return "Mixed performance, but the latest attempt was correct."
    return "Mixed performance with misconceptions still appearing in recent work."


def _deduplicate_misconceptions(group: pd.DataFrame) -> list[dict[str, object]]:
    misconceptions = OrderedDict()
    incorrect_rows = group.loc[~group["is_correct"]]
    for _, row in incorrect_rows.iterrows():
        label = row.get("misconception_label")
        if not label:
            continue
        misconceptions.setdefault(
            label,
            {
                "label": label,
                "severity": row.get("severity"),
                "explanation": row.get("misconception_explanation"),
                "teacher_action": row.get("teacher_action"),
            },
        )
    return list(misconceptions.values())


def compute_mastery_records(analyzed_df: pd.DataFrame) -> list[ConceptMastery]:
    """Compute one mastery record per student and concept."""

    if analyzed_df.empty:
        logger.info("No valid data available for mastery scoring.")
        return []

    mastery_records: list[ConceptMastery] = []
    grouped = analyzed_df.groupby(["student_id", "subject", "concept"], sort=True)

    for (student_id, subject, concept), group in grouped:
        ordered_group = group.sort_values("timestamp").reset_index(drop=True)
        weights = _recency_weights(ordered_group)
        weighted_correctness = (
            ordered_group["is_correct"].astype(int).mul(weights).sum() / weights.sum()
        )
        base_score = weighted_correctness * 100.0

        incorrect_rows = ordered_group.loc[~ordered_group["is_correct"]]
        if incorrect_rows.empty:
            severity_penalty = 0.0
        else:
            incorrect_weights = weights.loc[incorrect_rows.index]
            weighted_severity = (
                incorrect_rows["severity"]
                .map(SEVERITY_POINTS)
                .fillna(SEVERITY_POINTS["medium"])
                .mul(incorrect_weights)
                .sum()
                / incorrect_weights.sum()
            )
            incorrect_share = len(incorrect_rows) / len(ordered_group)
            severity_penalty = weighted_severity * incorrect_share * 1.5

        recovery_bonus = 0.0
        last_incorrect_index = (
            incorrect_rows.index.max() if not incorrect_rows.empty else None
        )
        if last_incorrect_index is not None:
            later_rows = ordered_group.loc[ordered_group.index > last_incorrect_index]
            if not later_rows.empty and later_rows["is_correct"].all():
                recovery_bonus += min(12.0, 6.0 + 2.0 * len(later_rows))
            elif not later_rows.empty and later_rows["is_correct"].iloc[-1]:
                recovery_bonus += 5.0

        if len(ordered_group) >= 2 and ordered_group["is_correct"].iloc[-2:].all():
            recovery_bonus += 3.0

        mastery_score = round(
            _clamp(base_score - severity_penalty + recovery_bonus, 0.0, 100.0), 2
        )

        mastery_records.append(
            ConceptMastery(
                student_id=student_id,
                subject=subject,
                concept=concept,
                mastery_score=mastery_score,
                total_attempts=int(len(ordered_group)),
                correct_attempts=int(ordered_group["is_correct"].sum()),
                incorrect_attempts=int((~ordered_group["is_correct"]).sum()),
                trend_summary=_trend_summary(ordered_group),
                identified_misconceptions=_deduplicate_misconceptions(ordered_group),
                latest_activity=timestamp_to_iso(ordered_group["timestamp"].max()),
            )
        )

    logger.info("Computed %s mastery records.", len(mastery_records))
    return mastery_records

