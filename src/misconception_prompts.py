"""Reusable prompts for misconception classification."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.prompts import PromptTemplate


RESPONSE_SCHEMA = {
    "misconception_label": "string",
    "misconception_explanation": "string",
    "severity": "low | medium | high",
    "confidence": 0.0,
    "teacher_action": "string",
}

ZERO_SHOT_TEMPLATE = PromptTemplate.from_template(
    """
You are an educational data analyst supporting teachers.

Analyze one incorrect student submission and infer the most likely misconception.

Strict rules:
- Use only the fields provided in the student interaction JSON.
- Do not assume student intent, prior lessons, diagrams, or missing context.
- If the evidence is weak, stay conservative in both the label and confidence.
- Return valid JSON only.
- Do not wrap the JSON in markdown fences.
- Do not add commentary before or after the JSON.
- Keep the explanation concise and teacher-friendly.

Return exactly this JSON schema:
{response_schema}

Student interaction JSON:
{submission_json}
""".strip()
)

FEW_SHOT_EXAMPLES = [
    {
        "input_json": json.dumps(
            {
                "student_id": "S100",
                "subject": "Math",
                "concept": "Fractions",
                "question_text": "Add 1/3 + 1/6.",
                "correct_answer": "1/2",
                "student_answer": "2/9",
                "is_correct": False,
                "timestamp": "2026-03-01T09:00:00Z",
            },
            indent=2,
        ),
        "output_json": json.dumps(
            {
                "misconception_label": "Adds numerators and denominators directly",
                "misconception_explanation": "The student appears to combine both numerators and denominators instead of finding a common denominator.",
                "severity": "high",
                "confidence": 0.93,
                "teacher_action": "Reinforce how equivalent fractions create a shared denominator before addition.",
            }
        ),
    },
    {
        "input_json": json.dumps(
            {
                "student_id": "S101",
                "subject": "Physics",
                "concept": "Kinematics",
                "question_text": "A car starts at 3 m/s and accelerates at 2 m/s^2 for 4 s. Find final velocity using v = u + at.",
                "correct_answer": "11 m/s",
                "student_answer": "9 m/s",
                "is_correct": False,
                "timestamp": "2026-03-03T11:00:00Z",
            },
            indent=2,
        ),
        "output_json": json.dumps(
            {
                "misconception_label": "Treats at as a simple addition term",
                "misconception_explanation": "The student likely added u, a, and t directly instead of multiplying acceleration by time in v = u + at.",
                "severity": "medium",
                "confidence": 0.9,
                "teacher_action": "Model substitution step by step and highlight that at is a product before adding to u.",
            }
        ),
    },
    {
        "input_json": json.dumps(
            {
                "student_id": "S102",
                "subject": "Physics",
                "concept": "Kinematics",
                "question_text": "A runner travels 20 m in 4 s. What is the speed?",
                "correct_answer": "5 m/s",
                "student_answer": "80 m/s",
                "is_correct": False,
                "timestamp": "2026-03-05T12:00:00Z",
            },
            indent=2,
        ),
        "output_json": json.dumps(
            {
                "misconception_label": "Uses multiplication instead of division for speed",
                "misconception_explanation": "The student likely multiplied distance and time instead of dividing distance by time.",
                "severity": "high",
                "confidence": 0.94,
                "teacher_action": "Revisit the speed formula and compare worked examples that distinguish multiply from divide decisions.",
            }
        ),
    },
]

EXAMPLE_PROMPT = PromptTemplate(
    input_variables=["input_json", "output_json"],
    template="Example interaction:\n{input_json}\nExpected JSON output:\n{output_json}",
)

FEW_SHOT_PREFIX = """
You are an educational data analyst supporting teachers.

Analyze one incorrect student submission and infer the most likely misconception.

Strict rules:
- Use only the fields provided in the student interaction JSON.
- Do not assume student intent, prior lessons, diagrams, or missing context.
- If the evidence is weak, stay conservative in both the label and confidence.
- Return valid JSON only.
- Do not wrap the JSON in markdown fences.
- Do not add commentary before or after the JSON.
- Keep the explanation concise and teacher-friendly.

Return exactly this JSON schema:
{response_schema}

Use the examples only as formatting and reasoning style guides.
""".strip()

FEW_SHOT_SUFFIX = "Now analyze this student interaction JSON:\n{submission_json}"


def build_prompt(submission: dict[str, Any], strategy: str = "few_shot") -> str:
    """Render the chosen prompt as a plain string."""

    submission_json = json.dumps(submission, indent=2, ensure_ascii=False, default=str)
    response_schema = json.dumps(RESPONSE_SCHEMA, indent=2)
    if strategy == "zero_shot":
        return ZERO_SHOT_TEMPLATE.format(
            response_schema=response_schema,
            submission_json=submission_json,
        )
    rendered_examples = "\n\n".join(
        EXAMPLE_PROMPT.format(**example) for example in FEW_SHOT_EXAMPLES
    )
    prompt_parts = [
        FEW_SHOT_PREFIX.format(response_schema=response_schema),
        rendered_examples,
        FEW_SHOT_SUFFIX.format(submission_json=submission_json),
    ]
    return "\n\n".join(prompt_parts)
