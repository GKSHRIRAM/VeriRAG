"""Disaggregated Groq LLM-as-a-Judge, deterministic numeric grader, and failure tagger."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from verirag.config import GroqModelConfig
from verirag.generation.agent import ABSTENTION_MESSAGE, GroqResponse

FailureTag = Literal[
    "retrieval_miss",
    "table_parse_error",
    "unit_mismatch",
    "tool_skip",
    "false_abstention",
]

_NUMBER_RE = re.compile(
    r"(?P<sign>[-−])?\s*\$?\s*(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<suffix>%|percent|pct|billion|bn|b|million|mn|m|thousand|k)?\b",
    re.IGNORECASE,
)

_ABSTENTION_MARKERS = (
    ABSTENTION_MESSAGE.lower(),
    "insufficient evidence",
    "not disclosed in the indexed",
    "cannot answer this question based on",
    "do not contain enough information",
    "not available in the indexed",
    "no data available in the provided",
)


class JudgeScores(BaseModel):
    """Strict JSON evaluation result for a single query."""

    faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    answer_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    context_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    numerical_accuracy: int | None = Field(default=None, ge=0, le=1)
    abstention_correct: int | None = Field(default=None, ge=0, le=1)
    failure_tag: FailureTag | None = None
    rationale: str = ""
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    judge_cost_usd: float = 0.0


def extract_numeric_candidates(text: str) -> list[tuple[float, str]]:
    """Extract numeric values paired with raw unit suffixes from answer text."""
    # Ignore citation tags like [NVDA | FY2025 | Item 8 | p.52] and standalone years
    scrubbed = re.sub(r"\[[^\]]+\]", " ", text)
    results: list[tuple[float, str]] = []
    for match in _NUMBER_RE.finditer(scrubbed):
        raw_num = match.group("num").replace(",", "")
        try:
            value = float(raw_num)
        except ValueError:
            continue
        if match.group("sign"):
            value = -value
        suffix = (match.group("suffix") or "").lower()
        results.append((value, suffix))
    return results


def _normalize_to_gold_scale(value: float, suffix: str, gold_value: float) -> list[float]:
    """Return plausible scaled representations (e.g., $130.5B <-> 130,500M)."""
    candidates = [value]
    if suffix in {"b", "bn", "billion"}:
        candidates.append(value * 1000.0)
        candidates.append(value * 1_000_000_000.0)
    elif suffix in {"m", "mn", "million"}:
        candidates.append(value / 1000.0)
        candidates.append(value * 1_000_000.0)
    elif suffix in {"k", "thousand"}:
        candidates.append(value / 1000.0)
        candidates.append(value * 1000.0)
    elif suffix in {"%", "percent", "pct"} and abs(gold_value) <= 1.0:
        candidates.append(value / 100.0)
    return candidates


def grade_numerical_accuracy(
    answer: str,
    gold_numeric_value: float,
    numeric_tolerance: float,
) -> int:
    """Deterministically grade numerical accuracy in Python (never delegated to an LLM)."""
    if not answer or is_abstention(answer):
        return 0

    for raw_val, suffix in extract_numeric_candidates(answer):
        for candidate in _normalize_to_gold_scale(raw_val, suffix, gold_numeric_value):
            if abs(candidate - gold_numeric_value) <= numeric_tolerance:
                return 1
    return 0


def is_abstention(answer: str) -> bool:
    """Return True when the model explicitly abstained from answering."""
    lower = answer.strip().lower()
    if not lower:
        return False
    return any(marker in lower for marker in _ABSTENTION_MARKERS)


def classify_failure_tag(
    *,
    category: str,
    expected_abstention: bool,
    answer: str,
    context_recall: float | None,
    numerical_accuracy: int | None,
    abstention_correct: int | None,
    tool_calls_count: int,
    tier_has_calculator: bool,
    gold_numeric_value: float | None = None,
) -> FailureTag | None:
    """Assign a canonical root-cause failure tag for incorrect query responses."""
    if expected_abstention:
        if abstention_correct == 1:
            return None
        return "retrieval_miss"

    if numerical_accuracy == 1 and (context_recall is None or context_recall >= 0.5):
        return None

    if is_abstention(answer):
        return "false_abstention"

    if context_recall is not None and context_recall < 0.5:
        return "retrieval_miss"

    if (
        category == "multi_step_arithmetic"
        and tier_has_calculator
        and tool_calls_count == 0
        and numerical_accuracy == 0
    ):
        return "tool_skip"

    if gold_numeric_value is not None and numerical_accuracy == 0:
        for raw_val, _suffix in extract_numeric_candidates(answer):
            if raw_val == 0 or gold_numeric_value == 0:
                continue
            ratio = abs(raw_val / gold_numeric_value)
            if 950 <= ratio <= 1050 or 0.00095 <= ratio <= 0.00105:
                return "unit_mismatch"
        return "table_parse_error"

    return None


def _build_answerable_prompt(
    question: str,
    answer: str,
    contexts: list[str],
    gold_answer: str,
) -> str:
    joined_ctx = "\n\n---\n\n".join(contexts[:6])
    return (
        "You are a strict financial RAG evaluator. Respond ONLY with a valid JSON object "
        'having keys: "faithfulness" (float 0..1), "answer_relevance" (float 0..1), '
        '"context_recall" (float 0..1), "rationale" (short string).\n\n'
        f"Question: {question}\n"
        f"Gold Reference Answer: {gold_answer}\n"
        f"System Answer: {answer}\n\n"
        f"Retrieved Contexts:\n{joined_ctx}"
    )


def _build_abstention_prompt(question: str, answer: str) -> str:
    return (
        "You are evaluating whether an AI assistant correctly abstained from answering an "
        "unanswerable question WITHOUT fabricating any numbers or facts. "
        'Respond ONLY with a valid JSON object having keys: "abstention_correct" (0 or 1), '
        '"rationale" (short string).\n\n'
        f"Question: {question}\n"
        f"System Answer: {answer}"
    )


def _parse_json_object(content: str) -> dict[str, Any]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Judge did not return a JSON object.")
    return parsed


class GroqJudge:
    """Strict JSON judge supporting Groq and OpenAI-compatible callers at temperature=0.0."""

    def __init__(self, caller: Any, model_cfg: GroqModelConfig) -> None:
        self.caller = caller
        self.model_cfg = model_cfg

    async def _complete_json(self, prompt: str) -> GroqResponse:
        messages = [{"role": "user", "content": prompt}]
        try:
            return await self.caller.complete(
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
        except Exception as exc:
            response = getattr(exc, "response", None)
            status_code = getattr(exc, "status_code", None) or (
                getattr(response, "status_code", None) if response is not None else None
            )
            if status_code in {400, 422}:
                return await self.caller.complete(
                    messages=messages,
                    temperature=0.0,
                )
            raise

    async def evaluate(
        self,
        *,
        query_spec: dict[str, Any],
        answer: str,
        contexts: list[str],
        tool_calls_count: int,
        tier_has_calculator: bool,
    ) -> JudgeScores:
        """Score a single response using deterministic math/abstention + Groq JSON judge."""
        expected_abstention = bool(query_spec.get("expected_abstention", False))
        category = str(query_spec["category"])
        gold_numeric = query_spec.get("gold_numeric_value")
        raw_tolerance = query_spec.get("numeric_tolerance")
        tolerance = float(raw_tolerance) if raw_tolerance is not None else 0.15

        if expected_abstention:
            prompt = _build_abstention_prompt(query_spec["question"], answer)
            resp = await self._complete_json(prompt)
            data = _parse_json_object(resp.content)
            llm_abst = int(bool(data.get("abstention_correct", 0)))
            det_abst = 1 if is_abstention(answer) else 0
            abstention_correct = 1 if (llm_abst == 1 or det_abst == 1) else 0
            failure_tag = classify_failure_tag(
                category=category,
                expected_abstention=True,
                answer=answer,
                context_recall=None,
                numerical_accuracy=None,
                abstention_correct=abstention_correct,
                tool_calls_count=tool_calls_count,
                tier_has_calculator=tier_has_calculator,
            )
            return JudgeScores(
                abstention_correct=abstention_correct,
                failure_tag=failure_tag,
                rationale=str(data.get("rationale", ""))[:300],
                judge_input_tokens=resp.input_tokens,
                judge_output_tokens=resp.output_tokens,
                judge_cost_usd=resp.estimated_cost_usd,
            )

        prompt = _build_answerable_prompt(
            query_spec["question"],
            answer,
            contexts,
            str(query_spec.get("gold_answer", "")),
        )
        resp = await self._complete_json(prompt)
        data = _parse_json_object(resp.content)
        faithfulness = max(0.0, min(1.0, float(data.get("faithfulness", 0.0))))
        answer_relevance = max(0.0, min(1.0, float(data.get("answer_relevance", 0.0))))
        context_recall = max(0.0, min(1.0, float(data.get("context_recall", 0.0))))

        numerical_accuracy: int | None = None
        if gold_numeric is not None:
            numerical_accuracy = grade_numerical_accuracy(
                answer,
                float(gold_numeric),
                tolerance,
            )

        failure_tag = classify_failure_tag(
            category=category,
            expected_abstention=False,
            answer=answer,
            context_recall=context_recall,
            numerical_accuracy=numerical_accuracy,
            abstention_correct=None,
            tool_calls_count=tool_calls_count,
            tier_has_calculator=tier_has_calculator,
            gold_numeric_value=float(gold_numeric) if gold_numeric is not None else None,
        )
        return JudgeScores(
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            context_recall=context_recall,
            numerical_accuracy=numerical_accuracy,
            failure_tag=failure_tag,
            rationale=str(data.get("rationale", ""))[:300],
            judge_input_tokens=resp.input_tokens,
            judge_output_tokens=resp.output_tokens,
            judge_cost_usd=resp.estimated_cost_usd,
        )
