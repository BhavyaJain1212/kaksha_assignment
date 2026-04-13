# Misconception Analyzer Pipeline

Misconception Analyzer Pipeline is a lightweight Python mini-project for an AI tutor product. It ingests student math and physics interaction logs, validates and cleans the data, classifies misconceptions on incorrect answers with Gemini via LangChain, falls back to a deterministic mock classifier when Gemini is unavailable, and produces a teacher-facing JSON report with concept mastery insights.

The codebase is intentionally small but structured like an interview-ready service: modular pipeline stages, logging, robust edge-case handling, a minimal Flask surface, and a few targeted pytest checks.

## Folder structure

```text
.
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── student_logs.json
├── teacher_report.json
├── src
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── llm_client.py
│   ├── misconception_analyzer.py
│   ├── misconception_prompts.py
│   ├── pipeline.py
│   ├── report_builder.py
│   ├── schemas.py
│   ├── scoring.py
│   ├── utils.py
│   └── validator.py
├── static
│   ├── app.js
│   └── style.css
├── templates
│   └── index.html
└── tests
    ├── conftest.py
    ├── test_llm_fallback.py
    ├── test_scoring.py
    └── test_validator.py
```

## What the pipeline does

1. Loads raw JSON student logs into a Pandas DataFrame.
2. Validates required fields, types, timestamps, boolean formats, and duplicates.
3. Rejects malformed rows with explicit reasons instead of silently dropping them.
4. Sends incorrect submissions to Gemini through LangChain.
5. Falls back to a deterministic mock classifier if Gemini is missing, times out, or returns malformed output.
6. Computes a teacher-friendly concept mastery score per student and concept.
7. Writes a nested `teacher_report.json` with class and student views.

## Setup

### Requirements

- Python 3.11+
- Optional Gemini API key for live LLM calls

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Environment variables

`GEMINI_API_KEY` is optional. If it is blank or Gemini fails, the pipeline still runs end to end with the mock fallback.

Example `.env`:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-1.5-flash
PROMPT_STRATEGY=few_shot
FORCE_MOCK_LLM=false
LLM_TIMEOUT_SECONDS=15
LLM_MAX_RETRIES=2
INPUT_LOG_PATH=student_logs.json
OUTPUT_REPORT_PATH=teacher_report.json
FLASK_HOST=127.0.0.1
FLASK_PORT=5000
FLASK_DEBUG=false
LOG_LEVEL=INFO
```

## Run locally

### Make-like command set

```bash
# install once
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# run the pipeline from the CLI
python -m src.pipeline

# force the deterministic mock fallback
python -m src.pipeline --force-mock

# choose the zero-shot prompt explicitly
python -m src.pipeline --strategy zero_shot

# run the Flask app
python app.py

# run tests
python -m pytest -q
```

The default input file is `student_logs.json` and the default output file is `teacher_report.json`.

## Flask app

Start the server:

```bash
python app.py
```

Available endpoints:

- `GET /health` returns service status.
- `POST /run-pipeline` runs the full pipeline and returns the report JSON.
- `GET /report` returns the latest generated `teacher_report.json`.
- `GET /` serves a minimal HTML page to run the pipeline and inspect the report.

Example `curl` commands:

```bash
curl http://127.0.0.1:5000/health
```

```bash
curl -X POST http://127.0.0.1:5000/run-pipeline \
  -H "Content-Type: application/json" \
  -d '{"prompt_strategy":"few_shot","force_mock_llm":true}'
```

```bash
curl http://127.0.0.1:5000/report
```

## Prompting strategies

Two prompt strategies are implemented in `src/misconception_prompts.py`.

### Zero-shot JSON-constrained prompt

- Direct instructions plus a strict output schema
- Smaller prompt and lower latency
- Slightly more likely to drift on formatting in practice

### Few-shot prompt with examples

- Includes fraction and kinematics examples
- More stable for JSON structure and more consistent teacher-facing wording
- Slightly longer and more expensive than zero-shot

### Default choice

`few_shot` is the default because it is usually more stable for structured outputs and better aligned with the narrow misconception labels expected by the pipeline. `zero_shot` is still available for comparison or lower-token runs.

## LLM robustness and fallback behavior

The Gemini integration is wrapped with several protections:

- Environment-driven API key loading
- Retry logic with bounded backoff
- Timeout guard around model invocation
- JSON parsing with cleanup for noisy responses
- Deterministic mock fallback if Gemini is unavailable or malformed

The mock fallback is intentionally conservative. It uses transparent keyword and pattern matching for cases like:

- adding numerators and denominators directly in fraction addition
- multiplying distance and time instead of dividing for speed
- adding `u + a + t` instead of calculating `u + at`

This keeps the project runnable even with no network access or no Gemini key.

## Mastery score methodology

The `Concept Mastery Score` is designed to stay explainable and interview-friendly rather than mathematically fancy.

Formula components:

- Base score: weighted correctness rate, scaled to 0 to 100
- Recency weighting: newer attempts count more using a smooth decay from the latest timestamp
- Severity penalty: repeated high-severity misconceptions reduce the score more than low-severity ones
- Recovery bonus: students get credit if they later correct the concept after earlier mistakes
- Final clamp: score is bounded to 0 to 100

Why this is more useful than a raw percentage:

- it reflects recent understanding rather than treating old and new attempts equally
- it differentiates mild slips from deeper misconceptions
- it rewards recovery, which teachers usually care about

## Validation behavior

The validator handles:

- empty files
- invalid JSON
- missing required fields
- strange boolean formats
- invalid timestamps
- duplicates
- partial malformed records

Malformed rows are captured with explicit reasons in the final report under `rejected_rows`.

## Design decisions and tradeoffs

- Flask is kept intentionally thin so the pipeline logic stays reusable from CLI, tests, and HTTP.
- Pandas is used only where it helps with validation and grouping; the code avoids turning everything into opaque DataFrame tricks.
- The LLM integration returns structured objects early, which makes the scoring and reporting layers easier to test.
- The UI is minimal by design. The assignment emphasizes backend reliability, prompt engineering, and report quality over frontend polish.

## Possible future improvements

- add richer misconception taxonomies by subject
- persist historical reports to a database
- add per-class trend visualizations
- introduce async job execution for larger batches
- support bulk upload of multiple log files
- add stronger contract tests around live Gemini responses
