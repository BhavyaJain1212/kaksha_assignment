"""Raw JSON loading utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)


class DataLoadingError(Exception):
    """Raised when the input log file cannot be loaded safely."""


def load_student_logs(file_path: Path) -> pd.DataFrame:
    """Load student interaction logs into a DataFrame."""

    if not file_path.exists():
        raise DataLoadingError(f"Input file not found: {file_path}")

    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise DataLoadingError(f"Input file is empty: {file_path}")

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DataLoadingError(f"Invalid JSON format in {file_path}: {exc}") from exc

    if isinstance(payload, dict):
        payload = payload.get("records")

    if not isinstance(payload, list):
        raise DataLoadingError(
            "JSON input must be a list of records or an object with a 'records' list."
        )

    logger.info("Loaded %s raw log records from %s", len(payload), file_path.name)
    return pd.DataFrame(payload)

