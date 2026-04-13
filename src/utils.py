"""Utility helpers for logging, parsing, and serialization."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd


LOGGER_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(level: str = "INFO") -> None:
    """Configure process-wide logging once."""

    if logging.getLogger().handlers:
        logging.getLogger().setLevel(level)
        return
    logging.basicConfig(level=level, format=LOGGER_FORMAT)


def parse_bool(value: Any) -> bool | None:
    """Safely coerce a variety of boolean-like values."""

    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        mapping = {
            "true": True,
            "false": False,
            "yes": True,
            "no": False,
            "1": True,
            "0": False,
            "y": True,
            "n": False,
        }
        return mapping.get(normalized)
    return None


def coerce_text(value: Any) -> str | None:
    """Convert a value to a stripped string unless it is empty."""

    if value is None:
        return None
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def ensure_parent_dir(path: Path) -> None:
    """Create the parent directory for a file path when needed."""

    path.parent.mkdir(parents=True, exist_ok=True)


def json_dumps_pretty(payload: Any) -> str:
    """Render JSON with stable formatting."""

    return json.dumps(payload, indent=2, ensure_ascii=False)


def strip_markdown_fences(raw_text: str) -> str:
    """Remove common Markdown code fences from model output."""

    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    return cleaned


def extract_json_object(raw_text: str) -> str | None:
    """Try to isolate the first JSON object from a noisy string."""

    cleaned = strip_markdown_fences(raw_text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    candidate = cleaned[start : end + 1]
    candidate = candidate.replace("“", '"').replace("”", '"').replace("’", "'")
    candidate = re.sub(r",\s*}", "}", candidate)
    candidate = re.sub(r",\s*]", "]", candidate)
    return candidate


def safe_json_loads(raw_text: str) -> dict[str, Any] | None:
    """Attempt to parse a JSON object from a possibly noisy string."""

    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    candidate = extract_json_object(raw_text)
    if not candidate:
        return None

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None

    return parsed if isinstance(parsed, dict) else None


def timestamp_to_iso(value: Any) -> str | None:
    """Serialize pandas or datetime timestamps consistently."""

    if value is None:
        return None
    if hasattr(value, "isoformat"):
        text = value.isoformat()
        return text.replace("+00:00", "Z")
    return str(value)


def extract_numbers(text: str) -> list[float]:
    """Extract numeric values from text in their original order."""

    return [float(match) for match in re.findall(r"-?\d+(?:\.\d+)?", text)]
