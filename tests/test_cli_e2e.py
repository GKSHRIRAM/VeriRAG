"""End-to-end CLI smoke tests, gold dataset integrity, and telemetry schema validation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from typer.testing import CliRunner

from verirag.cli import app
from verirag.config import load_config
from verirag.eval.harness import EvalRunStore
from verirag.generation.agent import QueryTelemetry, append_telemetry

runner = CliRunner()


def test_cli_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("init-db", "ingest", "query", "eval", "report"):
        assert cmd in result.stdout


def test_gold_dataset_schema_and_category_distribution() -> None:
    cfg = load_config("config.yaml")
    dataset_path = Path(cfg.eval.dataset_path)
    assert dataset_path.is_file()

    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) >= 50

    counts = Counter(r["category"] for r in rows)
    assert counts["single_hop_factoid"] == 15
    assert counts["multi_step_arithmetic"] == 15
    assert counts["cross_company_comparative"] == 10
    assert counts["unanswerable"] == 10

    seen_ids: set[str] = set()
    for row in rows:
        qid = row["query_id"]
        assert qid not in seen_ids
        seen_ids.add(qid)
        assert row["question"].strip()
        assert row["gold_answer"].strip()
        assert "\\" not in row["gold_answer"]
        if row["expected_abstention"]:
            assert row["gold_numeric_value"] is None
        else:
            assert isinstance(row["gold_numeric_value"], (int, float))
            assert isinstance(row["numeric_tolerance"], (int, float))
            assert row["gold_citations"]


def test_telemetry_jsonl_canonical_schema(tmp_path: Path) -> None:
    out = tmp_path / "telemetry.jsonl"
    record = QueryTelemetry(
        trace_id="trace-123",
        tier="tier4_full",
        retrieval_latency_ms=18.4,
        rerank_status="success",
        rerank_latency_ms=142.1,
        rerank_fallback_used=False,
        tool_calls_count=1,
        llm_latency_ms=620.5,
        input_tokens=1840,
        output_tokens=210,
        estimated_cost_usd=0.000756,
        cited_doc_ids=["uuid-1", "uuid-2"],
    )
    append_telemetry(record, out)
    loaded = json.loads(out.read_text(encoding="utf-8").strip())
    assert set(loaded.keys()) == {
        "trace_id",
        "tier",
        "retrieval_latency_ms",
        "rerank_status",
        "rerank_latency_ms",
        "rerank_fallback_used",
        "tool_calls_count",
        "llm_latency_ms",
        "input_tokens",
        "output_tokens",
        "estimated_cost_usd",
        "cited_doc_ids",
    }


def test_cli_report_command_renders_from_sqlite(tmp_path: Path) -> None:
    sqlite_path = tmp_path / "eval_runs.sqlite"
    store = EvalRunStore(sqlite_path)
    store.ensure_run(
        run_id="smoke_run",
        git_sha="abc123def456",
        generator_model="openai/gpt-oss-120b",
        judge_model="qwen/qwen3.8-27b",
        corpus_count=10,
        dataset_path="data/eval/gold_dataset.jsonl",
    )
    store.save_result(
        {
            "run_id": "smoke_run",
            "tier": "tier4_full",
            "query_id": "calc_001",
            "category": "multi_step_arithmetic",
            "expected_abstention": False,
            "question": "NVDA YoY growth?",
            "gold_answer": "114.20%",
            "answer": "114.20% [NVDA | FY2025 | Item 8 | p.52]",
            "faithfulness": 0.96,
            "answer_relevance": 0.95,
            "context_recall": 0.92,
            "numerical_accuracy": 1,
            "abstention_correct": None,
            "failure_tag": None,
            "rationale": "Exact match",
            "retrieval_latency_ms": 14.0,
            "rerank_status": "success",
            "rerank_latency_ms": 110.0,
            "rerank_fallback_used": False,
            "tool_calls_count": 1,
            "llm_latency_ms": 480.0,
            "input_tokens": 1200,
            "output_tokens": 120,
            "estimated_cost_usd": 0.00048,
            "judge_input_tokens": 800,
            "judge_output_tokens": 100,
            "judge_cost_usd": 0.00104,
            "cited_doc_ids": ["doc-nvda-2025"],
        }
    )

    cfg_text = (
        Path("config.yaml")
        .read_text(encoding="utf-8")
        .replace(
            'sqlite_path: "results/eval_runs.sqlite"',
            f'sqlite_path: "{sqlite_path.as_posix()}"',
        )
    )
    temp_cfg = tmp_path / "config.yaml"
    temp_cfg.write_text(cfg_text, encoding="utf-8")
    report_out = tmp_path / "REPORT.md"

    result = runner.invoke(
        app,
        ["report", "--output", str(report_out), "--config", str(temp_cfg), "--run-id", "smoke_run"],
    )
    assert result.exit_code == 0, result.stdout
    assert report_out.is_file()
    content = report_out.read_text(encoding="utf-8")
    assert "## 1. Run Metadata" in content
    assert "## 5. Failure Taxonomy" in content
