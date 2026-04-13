"""Shared data models used across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class RejectedRecord:
    """A single rejected input row with human-readable reasons."""

    row_index: int
    reasons: list[str]
    record: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert the record to a JSON-serializable dictionary."""

        return asdict(self)


@dataclass(slots=True)
class MisconceptionResult:
    """Structured misconception analysis for one incorrect response."""

    misconception_label: str
    misconception_explanation: str
    severity: str
    confidence: float
    teacher_action: str
    source: str = "mock"
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a JSON-serializable dictionary."""

        return asdict(self)


@dataclass(slots=True)
class ConceptMastery:
    """Aggregated mastery insight for one student-concept pair."""

    student_id: str
    subject: str
    concept: str
    mastery_score: float
    total_attempts: int
    correct_attempts: int
    incorrect_attempts: int
    trend_summary: str
    identified_misconceptions: list[dict[str, Any]] = field(default_factory=list)
    latest_activity: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert the record to a JSON-serializable dictionary."""

        return asdict(self)


@dataclass(slots=True)
class ClassConceptInsight:
    """Teacher-facing class summary for one subject-concept cluster."""

    subject: str
    concept: str
    average_mastery_score: float
    students_tracked: int
    students_needing_support: list[str]
    common_misconceptions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Convert the record to a JSON-serializable dictionary."""

        return asdict(self)

