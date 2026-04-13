"""Flask entry point for the Misconception Analyzer Pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.config import AppConfig
from src.pipeline import PipelineExecutionError, run_pipeline
from src.utils import configure_logging


config = AppConfig.from_env()
configure_logging(config.log_level)
logger = logging.getLogger(__name__)

app = Flask(__name__)


def _load_report(report_path: Path) -> dict | None:
    if not report_path.exists():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        logger.exception("Latest report file exists but is not valid JSON.")
        return None


@app.get("/health")
def health() -> tuple[dict, int]:
    """Health check endpoint."""

    return {"status": "ok", "service": "misconception-analyzer-pipeline"}, 200


@app.post("/run-pipeline")
def run_pipeline_endpoint():
    """Run the pipeline and return the generated report."""

    payload = request.get_json(silent=True) or {}
    strategy = payload.get("prompt_strategy")
    force_mock = bool(payload.get("force_mock_llm", False))

    try:
        report = run_pipeline(
            prompt_strategy=strategy,
            force_mock_llm=force_mock,
        )
    except PipelineExecutionError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001 - returns safe server error payload.
        logger.exception("Unexpected server error while running the pipeline.")
        return jsonify({"status": "error", "message": str(exc)}), 500

    return jsonify(report), 200


@app.get("/report")
def get_report():
    """Return the latest generated teacher report if present."""

    report = _load_report(config.output_path)
    if report is None:
        return jsonify({"status": "error", "message": "teacher_report.json not found"}), 404
    return jsonify(report), 200


@app.get("/")
def index():
    """Serve a minimal dashboard to run the pipeline."""

    return render_template("index.html")


if __name__ == "__main__":
    app.run(host=config.flask_host, port=config.flask_port, debug=config.flask_debug)

