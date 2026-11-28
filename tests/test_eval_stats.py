"""Unit tests for McNemar's test, SQLite resume, and BENCHMARK_REPORT.md renderer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from verirag.config import load_config
from verirag.eval.harness import AblationHarness, EvalRunStore
from verirag.eval.judge import JudgeScores
from verirag.eval.stats import mcnemar_test, percentile, render_benchmark_report
from verirag.generation.agent import AgentResponse, QueryTelemetry


def test_mcnemar_zero_discordant_returns_one() -> None:
    res = mcnemar_test([1, 1, 0, 0], [1, 1, 0, 0])
    assert res.a_only_correct == 0
    assert res.b_only_correct == 0
    assert res.p_value == 1.0
    assert res.significant_005 is False


def test_mcnemar_significant_improvement() -> None:
    # 10 improvements, 0 regressions -> exact binomial p = 2 / 2^10 = 0.001953125
    res = mcnemar_test([1] * 10 + [1] * 5, [0] * 10 + [1] * 5)
    assert res.a_only_correct == 10
    assert res.b_only_correct == 0
    assert res.p_value == pytest.approx(2.0 / 1024.0, abs=1e-6)
    assert res.significant_005 is True


def test_percentile_interpolation() -> None:
    assert percentile([], 50) == 0.0
    assert percentile([42.0], 95) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0


class _StubAgent:
    def __init__(self) -> None:
        self.calls = 0

    async def answer(self, _q: str, *, tier: str, **_kwargs: Any) -> AgentResponse:
        self.calls += 1
        return AgentResponse(
            answer="114.20%",
            citations=["[NVDA | FY2025 | Item 8 | p.52]"],
            chunks=[],
            telemetry=QueryTelemetry(
                trace_id=f"t-{self.calls}",
                tier=tier,
                retrieval_latency_ms=15.0,
                rerank_status="success" if tier == "tier4_full" else "disabled",
                rerank_latency_ms=120.0 if tier == "tier4_full" else 0.0,
                rerank_fallback_used=False,
                tool_calls_count=1 if tier != "tier1_dense_only" else 0,
                llm_latency_ms=250.0,
                input_tokens=100,
                output_tokens=20,
                estimated_cost_usd=0.0001,
                cited_doc_ids=["doc-1"],
            ),
        )


class _StubJudge:
    async def evaluate(self, *, query_spec: dict[str, Any], **_kwargs: Any) -> JudgeScores:
        if query_spec["expected_abstention"]:
            return JudgeScores(abstention_correct=1, judge_cost_usd=0.0002)
        return JudgeScores(
            faithfulness=0.95,
            answer_relevance=0.92,
            context_recall=0.90,
            numerical_accuracy=1,
            judge_cost_usd=0.0002,
        )


async def test_harness_resume_skips_completed_queries_and_renders_report(
    tmp_path: Path,
) -> None:
    cfg = load_config("config.yaml")
    dataset = tmp_path / "mini.jsonl"
    dataset.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query_id": "q1",
                        "category": "multi_step_arithmetic",
                        "tickers": ["NVDA"],
                        "fiscal_years": [2024, 2025],
                        "question": "Q1",
                        "gold_answer": "114.20%",
                        "gold_numeric_value": 114.2,
                        "numeric_tolerance": 0.15,
                        "expected_abstention": False,
                    }
                ),
                json.dumps(
                    {
                        "query_id": "q2",
                        "category": "unanswerable",
                        "tickers": ["AAPL"],
                        "fiscal_years": [2025],
                        "question": "Q2",
                        "gold_answer": "Insufficient evidence",
                        "expected_abstention": True,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sqlite_path = tmp_path / "runs.sqlite"
    store = EvalRunStore(sqlite_path)
    agent = _StubAgent()
    harness = AblationHarness(
        cfg=cfg,
        agent=agent,  # type: ignore[arg-type]
        judge=_StubJudge(),  # type: ignore[arg-type]
        run_store=store,
    )

    run_id = await harness.run(
        tiers=list(cfg.eval.tiers),
        run_id="resume_test",
        corpus_count=10,
        dataset_path=dataset,
    )
    assert run_id == "resume_test"
    assert agent.calls == 8  # 4 tiers * 2 queries

    # Re-running the same run_id must skip every completed (tier, query_id)
    await harness.run(
        tiers=list(cfg.eval.tiers),
        run_id="resume_test",
        corpus_count=10,
        dataset_path=dataset,
    )
    assert agent.calls == 8

    # Inject one failure row so Failure Taxonomy section displays real rows
    store.save_result(
        {
            "run_id": "resume_test",
            "tier": "tier1_dense_only",
            "query_id": "q1",
            "category": "multi_step_arithmetic",
            "expected_abstention": False,
            "question": "Q1",
            "gold_answer": "114.20%",
            "answer": "95%",
            "faithfulness": 0.5,
            "answer_relevance": 0.8,
            "context_recall": 0.9,
            "numerical_accuracy": 0,
            "abstention_correct": None,
            "failure_tag": "table_parse_error",
            "rationale": "Wrong row read",
            "retrieval_latency_ms": 12.0,
            "rerank_status": "disabled",
            "rerank_latency_ms": 0.0,
            "rerank_fallback_used": False,
            "tool_calls_count": 0,
            "llm_latency_ms": 200.0,
            "input_tokens": 100,
            "output_tokens": 20,
            "estimated_cost_usd": 0.0001,
            "judge_input_tokens": 80,
            "judge_output_tokens": 15,
            "judge_cost_usd": 0.0002,
            "cited_doc_ids": ["doc-1"],
        }
    )

    report_path = tmp_path / "BENCHMARK_REPORT.md"
    md = render_benchmark_report(sqlite_path, report_path, run_id="resume_test")
    assert report_path.is_file()

    # Exact 5 required sections in strict order
    s1 = md.index("## 1. Run Metadata")
    s2 = md.index("## 2. 4-Tier Ablation Summary Table")
    s3 = md.index("## 3. Pairwise Significance (McNemar's Test)")
    s4 = md.index("## 4. Category Breakdown")
    s5 = md.index("## 5. Failure Taxonomy")
    assert s1 < s2 < s3 < s4 < s5
    assert "`tier2_dense_calc vs tier1_dense_only`" in md
    assert "`tier3_hybrid_calc vs tier2_dense_calc`" in md
    assert "`tier4_full vs tier3_hybrid_calc`" in md
    assert "`tier4_full vs tier1_dense_only`" in md
    assert "`table_parse_error`" in md
