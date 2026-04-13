"""End-to-end pipeline orchestration."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from .config import AppConfig
from .data_loader import DataLoadingError, load_student_logs
from .llm_client import GeminiLLMClient
from .misconception_analyzer import analyze_incorrect_submissions
from .report_builder import build_teacher_report
from .scoring import compute_mastery_records
from .utils import configure_logging, ensure_parent_dir
from .validator import validate_and_clean_logs


logger = logging.getLogger(__name__)


class PipelineExecutionError(Exception):
    """Raised when the pipeline cannot complete successfully."""


def run_pipeline(
    *,
    input_path: str | Path | None = None,
    output_path: str | Path | None = None,
    prompt_strategy: str | None = None,
    force_mock_llm: bool | None = None,
) -> dict[str, Any]:
    """Run the full misconception analyzer pipeline and return the report."""

    config = AppConfig.from_env()
    configure_logging(config.log_level)

    if input_path is not None:
        config.input_path = Path(input_path)
    if output_path is not None:
        config.output_path = Path(output_path)
    if prompt_strategy is not None:
        config.prompt_strategy = prompt_strategy  # type: ignore[assignment]
    if force_mock_llm is not None:
        config.force_mock_llm = force_mock_llm

    try:
        raw_df = load_student_logs(config.input_path)
    except DataLoadingError as exc:
        raise PipelineExecutionError(str(exc)) from exc

    validation_output = validate_and_clean_logs(raw_df)
    clean_df = validation_output.clean_df
    rejected_df = validation_output.rejected_df

    llm_client = GeminiLLMClient(config)
    analyzed_df = analyze_incorrect_submissions(
        clean_df,
        llm_client,
        strategy=config.prompt_strategy,
    )
    mastery_records = compute_mastery_records(analyzed_df)
    report = build_teacher_report(
        raw_df=raw_df,
        clean_df=clean_df,
        rejected_df=rejected_df,
        analyzed_df=analyzed_df,
        mastery_records=mastery_records,
        prompt_strategy=config.prompt_strategy,
    )

    ensure_parent_dir(config.output_path)
    config.output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    logger.info("Teacher report written to %s", config.output_path)
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""

    parser = argparse.ArgumentParser(description="Run the Misconception Analyzer Pipeline.")
    parser.add_argument(
        "--input",
        default=None,
        help="Path to the input JSON log file. Defaults to student_logs.json.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to the output JSON report. Defaults to teacher_report.json.",
    )
    parser.add_argument(
        "--strategy",
        choices=["zero_shot", "few_shot"],
        default=None,
        help="Prompt strategy for the LLM analysis.",
    )
    parser.add_argument(
        "--force-mock",
        action="store_true",
        help="Skip Gemini and use the deterministic mock classifier.",
    )
    return parser


def main() -> int:
    """CLI entry point."""

    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        run_pipeline(
            input_path=args.input,
            output_path=args.output,
            prompt_strategy=args.strategy,
            force_mock_llm=args.force_mock,
        )
    except PipelineExecutionError as exc:
        configure_logging()
        logger.error("Pipeline execution failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
