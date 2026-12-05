"""Unit tests for VeriRAG Pydantic v2 configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from verirag.config import load_config


def test_load_default_config() -> None:
    cfg = load_config(Path("config.yaml"))

    assert cfg.project.name == "verirag"
    assert cfg.corpus.tickers == ["GOOGL", "META", "NVDA", "MSFT", "PYPL"]
    assert cfg.corpus.sectors["PYPL"] == "FinTech"
    assert cfg.corpus.sectors["NVDA"] == "Big-Tech"
    assert cfg.corpus.ciks["NVDA"] == "0001045810"
    assert cfg.corpus.fiscal_years == [2024, 2025]

    assert cfg.qdrant.collection_name == "verirag_filings"
    assert cfg.qdrant.dense_dim == 384
    assert cfg.qdrant.rrf_k == 60
    assert cfg.qdrant.prefetch_limit == 30
    assert cfg.qdrant.rrf_top_n == 20
    assert cfg.qdrant.final_top_k == 6

    assert cfg.reranker.timeout_ms == 250
    assert cfg.calculator.max_expression_length == 256
    assert cfg.calculator.max_ast_depth == 16
    assert cfg.calculator.max_exponent == 100

    assert cfg.groq.generator.model == "openai/gpt-oss-120b"
    assert cfg.groq.judge.model == "qwen/qwen3.8-27b"
    assert cfg.groq.judge.temperature == 0.0
    assert cfg.groq.generator.reasoning_format == "hidden"
    assert cfg.groq.generator.input_cost_per_1m_usd == 0.0
    assert cfg.groq.generator.output_cost_per_1m_usd == 0.0
    assert cfg.groq.judge.input_cost_per_1m_usd == 0.0
    assert cfg.groq.judge.output_cost_per_1m_usd == 0.0
    assert cfg.groq.judge.min_delay_seconds >= 6.0
    assert cfg.eval.tiers == [
        "tier1_dense_only",
        "tier2_dense_calc",
        "tier3_hybrid_calc",
        "tier4_full",
    ]


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("POSTGRES_DSN", "postgresql://user:pass@db:5432/testdb")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant:6333")
    monkeypatch.setenv("VERIRAG_LOG_LEVEL", "DEBUG")

    cfg = load_config("config.yaml")
    assert cfg.env.groq_api_key == "gsk_test_key"
    assert cfg.env.postgres_dsn == "postgresql://user:pass@db:5432/testdb"
    assert cfg.env.qdrant_url == "http://qdrant:6333"
    assert cfg.env.verirag_log_level == "DEBUG"


def test_invalid_overlap_raises(tmp_path: Path) -> None:
    data = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    data["chunking"]["prose_overlap_tokens"] = data["chunking"]["prose_max_tokens"]
    bad_cfg = tmp_path / "bad_config.yaml"
    bad_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError, match="prose_overlap_tokens"):
        load_config(bad_cfg)


def test_missing_cik_mapping_raises(tmp_path: Path) -> None:
    data = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    del data["corpus"]["ciks"]["PYPL"]
    bad_cfg = tmp_path / "bad_config.yaml"
    bad_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError, match="Missing CIK mapping"):
        load_config(bad_cfg)


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nonexistent.yaml")
