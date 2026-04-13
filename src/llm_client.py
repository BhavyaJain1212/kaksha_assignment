"""LangChain Gemini client with deterministic mock fallback."""

from __future__ import annotations

import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import re
from typing import Any

from .config import AppConfig
from .misconception_prompts import build_prompt
from .schemas import MisconceptionResult
from .utils import extract_numbers, safe_json_loads

logger = logging.getLogger(__name__)

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:  # pragma: no cover - exercised only when dependency is missing.
    ChatGoogleGenerativeAI = None


SEVERITY_LEVELS = {"low", "medium", "high"}
SEVERITY_PENALTIES = {"low": 4, "medium": 9, "high": 16}


def normalize_misconception_payload(
    payload: dict[str, Any],
    *,
    source: str,
    fallback_reason: str | None = None,
) -> MisconceptionResult | None:
    """Validate and normalize a parsed misconception payload."""

    required_keys = {
        "misconception_label",
        "misconception_explanation",
        "severity",
        "confidence",
        "teacher_action",
    }
    if not required_keys.issubset(payload):
        return None

    severity = str(payload["severity"]).strip().lower()
    if severity not in SEVERITY_LEVELS:
        return None

    try:
        confidence = float(payload["confidence"])
    except (TypeError, ValueError):
        return None

    confidence = max(0.0, min(1.0, confidence))
    label = str(payload["misconception_label"]).strip()
    explanation = str(payload["misconception_explanation"]).strip()
    teacher_action = str(payload["teacher_action"]).strip()
    if not all([label, explanation, teacher_action]):
        return None

    return MisconceptionResult(
        misconception_label=label,
        misconception_explanation=explanation,
        severity=severity,
        confidence=confidence,
        teacher_action=teacher_action,
        source=source,
        fallback_reason=fallback_reason,
    )


def parse_misconception_response(raw_response: str) -> MisconceptionResult | None:
    """Parse raw LLM output into the expected structured result."""

    payload = safe_json_loads(raw_response)
    if payload is None:
        return None
    return normalize_misconception_payload(payload, source="gemini")


def mock_misconception_analysis(
    submission: dict[str, Any],
    *,
    fallback_reason: str | None = None,
) -> MisconceptionResult:
    """Create a deterministic fallback classification from input patterns."""

    subject = str(submission.get("subject", "")).strip().lower()
    concept = str(submission.get("concept", "")).strip().lower()
    question_text = str(submission.get("question_text", "")).strip()
    student_answer = str(submission.get("student_answer", "")).strip()
    correct_answer = str(submission.get("correct_answer", "")).strip()

    if "fraction" in concept or "fraction" in question_text.lower():
        fraction_matches = []
        fraction_matches = re.findall(r"(\d+)\s*/\s*(\d+)", question_text)
        student_fraction = re.findall(r"(\d+)\s*/\s*(\d+)", student_answer)
        if len(fraction_matches) >= 2 and student_fraction:
            first_num, first_den = map(int, fraction_matches[0])
            second_num, second_den = map(int, fraction_matches[1])
            answer_num, answer_den = map(int, student_fraction[0])
            if answer_num == first_num + second_num and answer_den == first_den + second_den:
                return MisconceptionResult(
                    misconception_label="Adds numerators and denominators directly",
                    misconception_explanation=(
                        "The response suggests the student combined both parts of the fractions "
                        "instead of finding a common denominator."
                    ),
                    severity="high",
                    confidence=0.92,
                    teacher_action=(
                        "Re-teach common denominators with a visual model and have the student "
                        "rename fractions before adding."
                    ),
                    source="mock",
                    fallback_reason=fallback_reason,
                )

        if student_answer.isdigit() and "/" in correct_answer:
            return MisconceptionResult(
                misconception_label="Loses the fractional form during simplification",
                misconception_explanation=(
                    "The student appears to collapse the result to a whole number when the answer "
                    "should remain a fraction."
                ),
                severity="medium",
                confidence=0.74,
                teacher_action=(
                    "Ask the student to explain why the denominator is still needed after simplification."
                ),
                source="mock",
                fallback_reason=fallback_reason,
            )

        return MisconceptionResult(
            misconception_label="Partial fraction procedure breakdown",
            misconception_explanation=(
                "The answer is incorrect, but the available evidence only supports a conservative "
                "fraction-procedure misconception label."
            ),
            severity="medium",
            confidence=0.58,
            teacher_action=(
                "Review the worked steps and ask the student to narrate each transformation aloud."
            ),
            source="mock",
            fallback_reason=fallback_reason,
        )

    if "kinematics" in concept or subject == "physics":
        numbers = extract_numbers(question_text)
        answer_numbers = extract_numbers(student_answer)
        correct_numbers = extract_numbers(correct_answer)
        answer_value = answer_numbers[0] if answer_numbers else None
        correct_value = correct_numbers[0] if correct_numbers else None
        lower_question = question_text.lower()

        if "speed" in lower_question and len(numbers) >= 2 and answer_value is not None:
            distance, time_value = numbers[0], numbers[1]
            if math.isclose(answer_value, distance * time_value, rel_tol=0.05):
                return MisconceptionResult(
                    misconception_label="Uses multiplication instead of division for speed",
                    misconception_explanation=(
                        "The student likely multiplied distance by time instead of dividing "
                        "distance by time."
                    ),
                    severity="high",
                    confidence=0.94,
                    teacher_action=(
                        "Contrast two speed examples and have the student identify why the quantity "
                        "should get smaller when time increases."
                    ),
                    source="mock",
                    fallback_reason=fallback_reason,
                )

        if "v = u + at" in lower_question and answer_value is not None:
            u_match = re.search(r"starts at\s+(-?\d+(?:\.\d+)?)", lower_question)
            a_match = re.search(r"accelerates at\s+(-?\d+(?:\.\d+)?)", lower_question)
            t_match = re.search(r"for\s+(-?\d+(?:\.\d+)?)\s*s", lower_question)
            if u_match and a_match and t_match:
                u_value = float(u_match.group(1))
                a_value = float(a_match.group(1))
                t_value = float(t_match.group(1))
            elif len(numbers) >= 3:
                u_value, a_value, t_value = numbers[0], numbers[1], numbers[2]
            else:
                u_value = a_value = t_value = None

            if (
                u_value is not None
                and a_value is not None
                and t_value is not None
                and math.isclose(answer_value, u_value + a_value + t_value, rel_tol=0.05)
            ):
                return MisconceptionResult(
                    misconception_label="Treats at as a simple addition term",
                    misconception_explanation=(
                        "The response suggests the student added u, a, and t directly instead of "
                        "multiplying acceleration by time first."
                    ),
                    severity="medium",
                    confidence=0.9,
                    teacher_action=(
                        "Model substitution one symbol at a time and circle the multiplication "
                        "inside at before computing the final sum."
                    ),
                    source="mock",
                    fallback_reason=fallback_reason,
                )

        if correct_value is not None and answer_value is not None and correct_value != answer_value:
            return MisconceptionResult(
                misconception_label="Formula substitution or arithmetic error in kinematics",
                misconception_explanation=(
                    "The response is inconsistent with the expected kinematics calculation, but the "
                    "available evidence does not support a narrower claim."
                ),
                severity="medium",
                confidence=0.67,
                teacher_action=(
                    "Check the student’s substitution line by line and verify both the formula choice "
                    "and arithmetic."
                ),
                source="mock",
                fallback_reason=fallback_reason,
            )

    return MisconceptionResult(
        misconception_label="Conservative fallback classification",
        misconception_explanation=(
            "The submission is incorrect, but the available fields do not justify a more specific "
            "misconception claim."
        ),
        severity="low",
        confidence=0.4,
        teacher_action=(
            "Review the student’s reasoning verbally before assigning targeted remediation."
        ),
        source="mock",
        fallback_reason=fallback_reason,
    )


class GeminiLLMClient:
    """Thin wrapper around Gemini through LangChain with fallback behavior."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._model = self._build_model()

    def _build_model(self) -> Any | None:
        if self.config.force_mock_llm:
            logger.info("FORCE_MOCK_LLM is enabled. Gemini calls will be skipped.")
            return None
        if not self.config.gemini_api_key:
            logger.info("GEMINI_API_KEY is not configured. Falling back to mock analysis.")
            return None
        if ChatGoogleGenerativeAI is None:
            logger.warning(
                "langchain-google-genai is unavailable. Falling back to mock analysis."
            )
            return None

        return ChatGoogleGenerativeAI(
            model=self.config.gemini_model,
            google_api_key=self.config.gemini_api_key,
            temperature=0.0,
        )

    def analyze_submission(
        self,
        submission: dict[str, Any],
        *,
        strategy: str | None = None,
    ) -> MisconceptionResult:
        """Analyze one incorrect submission with Gemini or mock fallback."""

        chosen_strategy = strategy or self.config.prompt_strategy
        prompt = build_prompt(submission, chosen_strategy)

        if self._model is None:
            return mock_misconception_analysis(
                submission,
                fallback_reason="gemini unavailable or disabled",
            )

        last_error: Exception | None = None
        for attempt in range(1, self.config.llm_max_retries + 1):
            try:
                response_text = self._invoke_with_timeout(prompt)
                parsed = parse_misconception_response(response_text)
                if parsed is not None:
                    logger.info(
                        "Gemini analysis succeeded for student=%s concept=%s on attempt %s.",
                        submission.get("student_id"),
                        submission.get("concept"),
                        attempt,
                    )
                    return parsed
                last_error = ValueError("model returned malformed JSON")
                logger.warning(
                    "Gemini returned malformed JSON for student=%s concept=%s on attempt %s.",
                    submission.get("student_id"),
                    submission.get("concept"),
                    attempt,
                )
            except Exception as exc:  # noqa: BLE001 - controlled fallback path.
                last_error = exc
                logger.warning(
                    "Gemini call failed for student=%s concept=%s on attempt %s: %s",
                    submission.get("student_id"),
                    submission.get("concept"),
                    attempt,
                    exc,
                )

            if attempt < self.config.llm_max_retries:
                time.sleep(0.8 * attempt)

        fallback_reason = str(last_error) if last_error else "unknown LLM failure"
        logger.warning(
            "Using mock fallback for student=%s concept=%s because %s.",
            submission.get("student_id"),
            submission.get("concept"),
            fallback_reason,
        )
        return mock_misconception_analysis(
            submission,
            fallback_reason=fallback_reason,
        )

    def _invoke_with_timeout(self, prompt: str) -> str:
        """Call the chat model with an external timeout guard."""

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._model.invoke, prompt)
            try:
                response = future.result(timeout=self.config.llm_timeout_seconds)
            except FutureTimeoutError as exc:
                future.cancel()
                raise TimeoutError(
                    f"LLM request exceeded {self.config.llm_timeout_seconds}s timeout"
                ) from exc

        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content)
