"""Application configuration helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv


PromptStrategy = Literal["zero_shot", "few_shot"]


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class AppConfig:
    """Runtime settings loaded from environment variables."""

    project_root: Path
    input_path: Path
    output_path: Path
    gemini_api_key: str | None
    gemini_model: str
    llm_timeout_seconds: int
    llm_max_retries: int
    prompt_strategy: PromptStrategy
    force_mock_llm: bool
    log_level: str
    flask_host: str
    flask_port: int
    flask_debug: bool

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Create a config object from the current environment."""

        load_dotenv()
        project_root = Path(__file__).resolve().parent.parent
        input_path = project_root / os.getenv("INPUT_LOG_PATH", "student_logs.json")
        output_path = project_root / os.getenv("OUTPUT_REPORT_PATH", "teacher_report.json")
        prompt_strategy = os.getenv("PROMPT_STRATEGY", "few_shot").strip().lower()
        if prompt_strategy not in {"zero_shot", "few_shot"}:
            prompt_strategy = "few_shot"

        return cls(
            project_root=project_root,
            input_path=input_path,
            output_path=output_path,
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
            llm_timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "15")),
            llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
            prompt_strategy=prompt_strategy,
            force_mock_llm=_env_bool("FORCE_MOCK_LLM", False),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            flask_host=os.getenv("FLASK_HOST", "127.0.0.1"),
            flask_port=int(os.getenv("FLASK_PORT", "5000")),
            flask_debug=_env_bool("FLASK_DEBUG", False),
        )

