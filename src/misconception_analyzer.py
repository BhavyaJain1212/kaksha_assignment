"""Batch misconception analysis for incorrect submissions."""

from __future__ import annotations

import logging

import pandas as pd

from .llm_client import GeminiLLMClient


logger = logging.getLogger(__name__)


ANALYSIS_COLUMNS = [
    "misconception_label",
    "misconception_explanation",
    "severity",
    "confidence",
    "teacher_action",
    "analysis_source",
    "analysis_fallback_reason",
]


def analyze_incorrect_submissions(
    clean_df: pd.DataFrame,
    llm_client: GeminiLLMClient,
    *,
    strategy: str,
) -> pd.DataFrame:
    """Annotate incorrect rows with misconception analysis results."""

    if clean_df.empty:
        result_df = clean_df.copy()
        for column in ANALYSIS_COLUMNS:
            result_df[column] = pd.Series(dtype="object")
        return result_df

    result_df = clean_df.copy()
    for column in ANALYSIS_COLUMNS:
        result_df[column] = None

    incorrect_mask = ~result_df["is_correct"]
    incorrect_rows = result_df.loc[incorrect_mask]

    if incorrect_rows.empty:
        logger.info("No incorrect submissions found. Skipping misconception analysis.")
        result_df.loc[:, "analysis_source"] = "not_applicable"
        return result_df

    for row_index, row in incorrect_rows.iterrows():
        analysis = llm_client.analyze_submission(
            row[
                [
                    "student_id",
                    "subject",
                    "concept",
                    "question_text",
                    "correct_answer",
                    "student_answer",
                    "is_correct",
                    "timestamp",
                ]
            ].to_dict(),
            strategy=strategy,
        )
        result_df.at[row_index, "misconception_label"] = analysis.misconception_label
        result_df.at[row_index, "misconception_explanation"] = (
            analysis.misconception_explanation
        )
        result_df.at[row_index, "severity"] = analysis.severity
        result_df.at[row_index, "confidence"] = analysis.confidence
        result_df.at[row_index, "teacher_action"] = analysis.teacher_action
        result_df.at[row_index, "analysis_source"] = analysis.source
        result_df.at[row_index, "analysis_fallback_reason"] = analysis.fallback_reason

    result_df.loc[result_df["is_correct"], "analysis_source"] = "not_applicable"
    return result_df

