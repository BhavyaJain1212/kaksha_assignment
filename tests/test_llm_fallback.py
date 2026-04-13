from __future__ import annotations

from src.llm_client import mock_misconception_analysis, parse_misconception_response


def test_parse_misconception_response_recovers_from_wrapped_json() -> None:
    raw_response = """
    Here is the result:
    ```json
    {
      "misconception_label": "Adds numerators and denominators directly",
      "misconception_explanation": "The student combined the two parts of the fractions directly.",
      "severity": "high",
      "confidence": 0.91,
      "teacher_action": "Review common denominators."
    }
    ```
    """

    parsed = parse_misconception_response(raw_response)

    assert parsed is not None
    assert parsed.misconception_label == "Adds numerators and denominators directly"
    assert parsed.severity == "high"


def test_mock_misconception_analysis_is_deterministic_for_speed_error() -> None:
    submission = {
        "student_id": "S001",
        "subject": "Physics",
        "concept": "Kinematics",
        "question_text": "A cart travels 20 m in 4 s. What is its speed?",
        "correct_answer": "5 m/s",
        "student_answer": "80 m/s",
        "is_correct": False,
        "timestamp": "2026-04-02T09:00:00Z",
    }

    result = mock_misconception_analysis(submission, fallback_reason="test")

    assert result.source == "mock"
    assert result.fallback_reason == "test"
    assert result.misconception_label == "Uses multiplication instead of division for speed"
    assert result.severity == "high"


def test_mock_misconception_analysis_detects_u_plus_a_plus_t_error() -> None:
    submission = {
        "student_id": "S003",
        "subject": "Physics",
        "concept": "Kinematics",
        "question_text": (
            "A car starts at 3 m/s and accelerates at 2 m/s^2 for 4 s. "
            "Find final velocity using v = u + at."
        ),
        "correct_answer": "11 m/s",
        "student_answer": "9 m/s",
        "is_correct": False,
        "timestamp": "2026-04-05T13:00:00Z",
    }

    result = mock_misconception_analysis(submission, fallback_reason="test")

    assert result.misconception_label == "Treats at as a simple addition term"
    assert result.severity == "medium"
