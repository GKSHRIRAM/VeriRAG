"""Unit tests for deterministic numeric grading, abstention detection, and failure tagging."""

from __future__ import annotations

import pytest

from verirag.config import GroqModelConfig
from verirag.eval.judge import (
    GroqJudge,
    classify_failure_tag,
    grade_numerical_accuracy,
    is_abstention,
)
from verirag.generation.agent import ABSTENTION_MESSAGE, GroqResponse


@pytest.mark.parametrize(
    ("answer", "gold", "tol", "expected"),
    [
        ("YoY revenue growth was 114.20% [NVDA | FY2025 | Item 8 | p.52].", 114.2, 0.15, 1),
        ("Total revenue was $130,497 million.", 130497.0, 1.0, 1),
        ("Total revenue was $130.5 billion.", 130497.0, 10.0, 1),
        ("Operating margin stood at 62.4%.", 62.42, 0.15, 1),
        ("Revenue grew by 99.5%.", 114.2, 0.15, 0),
        ("Free cash flow declined to -$12.4M.", -12.4, 0.1, 1),
        (ABSTENTION_MESSAGE, 114.2, 0.15, 0),
    ],
)
def test_grade_numerical_accuracy(answer: str, gold: float, tol: float, expected: int) -> None:
    assert grade_numerical_accuracy(answer, gold, tol) == expected


def test_abstention_detection() -> None:
    assert is_abstention(ABSTENTION_MESSAGE) is True
    assert is_abstention("There is insufficient evidence in the filings.") is True
    assert is_abstention("NVIDIA's revenue was $130,497M.") is False


def test_failure_taxonomy_tagging() -> None:
    assert (
        classify_failure_tag(
            category="unanswerable",
            expected_abstention=True,
            answer="Revenue was $500M.",
            context_recall=None,
            numerical_accuracy=None,
            abstention_correct=0,
            tool_calls_count=0,
            tier_has_calculator=True,
        )
        == "retrieval_miss"
    )
    assert (
        classify_failure_tag(
            category="multi_step_arithmetic",
            expected_abstention=False,
            answer=ABSTENTION_MESSAGE,
            context_recall=0.9,
            numerical_accuracy=0,
            abstention_correct=None,
            tool_calls_count=0,
            tier_has_calculator=True,
            gold_numeric_value=114.2,
        )
        == "false_abstention"
    )
    assert (
        classify_failure_tag(
            category="multi_step_arithmetic",
            expected_abstention=False,
            answer="Growth was about 108%.",
            context_recall=0.9,
            numerical_accuracy=0,
            abstention_correct=None,
            tool_calls_count=0,
            tier_has_calculator=True,
            gold_numeric_value=114.2,
        )
        == "tool_skip"
    )
    assert (
        classify_failure_tag(
            category="single_hop_factoid",
            expected_abstention=False,
            answer="Revenue was 130.5.",
            context_recall=0.9,
            numerical_accuracy=0,
            abstention_correct=None,
            tool_calls_count=0,
            tier_has_calculator=False,
            gold_numeric_value=130497.0,
        )
        == "unit_mismatch"
    )
    assert (
        classify_failure_tag(
            category="single_hop_factoid",
            expected_abstention=False,
            answer="Revenue was 125,000.",
            context_recall=0.2,
            numerical_accuracy=0,
            abstention_correct=None,
            tool_calls_count=0,
            tier_has_calculator=False,
            gold_numeric_value=130497.0,
        )
        == "retrieval_miss"
    )
    assert (
        classify_failure_tag(
            category="single_hop_factoid",
            expected_abstention=False,
            answer="Revenue was 125,000.",
            context_recall=0.9,
            numerical_accuracy=0,
            abstention_correct=None,
            tool_calls_count=0,
            tier_has_calculator=False,
            gold_numeric_value=130497.0,
        )
        == "table_parse_error"
    )


async def test_judge_handles_null_numeric_tolerance_on_unanswerable() -> None:
    class _StubCaller:
        async def complete(self, **_kwargs: object) -> GroqResponse:
            return GroqResponse(
                content='{"abstention_correct": 1, "rationale": "Abstained cleanly."}',
                input_tokens=40,
                output_tokens=12,
            )

    judge = GroqJudge(
        caller=_StubCaller(),
        model_cfg=GroqModelConfig(
            model="stub",
            temperature=0.0,
            max_tokens=256,
            input_cost_per_1m_usd=0.0,
            output_cost_per_1m_usd=0.0,
            min_delay_seconds=0.0,
            max_retries=1,
        ),
    )
    scores = await judge.evaluate(
        query_spec={
            "query_id": "unans_001",
            "category": "unanswerable",
            "question": "What was Tesla's FY2025 revenue?",
            "expected_abstention": True,
            "gold_numeric_value": None,
            "numeric_tolerance": None,
        },
        answer=ABSTENTION_MESSAGE,
        contexts=[],
        tool_calls_count=0,
        tier_has_calculator=False,
    )
    assert scores.abstention_correct == 1
    assert scores.failure_tag is None
