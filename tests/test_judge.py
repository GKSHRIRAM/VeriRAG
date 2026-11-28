"""Unit tests for deterministic numeric grading, abstention detection, and failure tagging."""

from __future__ import annotations

import pytest

from verirag.eval.judge import (
    classify_failure_tag,
    grade_numerical_accuracy,
    is_abstention,
)
from verirag.generation.agent import ABSTENTION_MESSAGE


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
