"""Pydantic v2 configuration loader for config.yaml and environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Sector = Literal["Big-Tech", "FinTech"]
TierName = Literal[
    "tier1_dense_only",
    "tier2_dense_calc",
    "tier3_hybrid_calc",
    "tier4_full",
]


class ProjectConfig(BaseModel):
    name: str
    version: str


class CorpusConfig(BaseModel):
    tickers: list[str]
    sectors: dict[str, Sector]
    ciks: dict[str, str]
    fiscal_years: list[int]

    @model_validator(mode="after")
    def validate_ticker_mappings(self) -> CorpusConfig:
        missing_sectors = [t for t in self.tickers if t not in self.sectors]
        if missing_sectors:
            raise ValueError(f"Missing sector mapping for tickers: {missing_sectors}")
        missing_ciks = [t for t in self.tickers if t not in self.ciks]
        if missing_ciks:
            raise ValueError(f"Missing CIK mapping for tickers: {missing_ciks}")
        return self


class ChunkingConfig(BaseModel):
    parser_backend: Literal["fast_layout", "docling"] = "fast_layout"
    prose_max_tokens: int = Field(gt=0)
    prose_overlap_tokens: int = Field(ge=0)
    table_max_tokens: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_overlap(self) -> ChunkingConfig:
        if self.prose_overlap_tokens >= self.prose_max_tokens:
            raise ValueError("prose_overlap_tokens must be smaller than prose_max_tokens")
        return self


class QdrantConfig(BaseModel):
    collection_name: str
    dense_model: str
    dense_dim: int = Field(gt=0)
    sparse_model: str
    rrf_k: int = Field(gt=0)
    prefetch_limit: int = Field(gt=0)
    rrf_top_n: int = Field(gt=0)
    final_top_k: int = Field(gt=0)


class RerankerConfig(BaseModel):
    model: str
    backend: str
    timeout_ms: int = Field(gt=0)
    warmup_on_start: bool = True


class CalculatorConfig(BaseModel):
    max_expression_length: int = Field(gt=0)
    max_ast_depth: int = Field(gt=0)
    max_exponent: int = Field(gt=0)


class GroqModelConfig(BaseModel):
    model: str
    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(gt=0)
    reasoning_format: Literal["hidden", "parsed", "raw"] | None = "hidden"
    input_cost_per_1m_usd: float = Field(ge=0.0)
    output_cost_per_1m_usd: float = Field(ge=0.0)
    min_delay_seconds: float = Field(ge=0.0)
    max_retries: int = Field(ge=0)


class GroqConfig(BaseModel):
    generator: GroqModelConfig
    judge: GroqModelConfig


class LLMConfig(BaseModel):
    """Universal OpenAI-compatible LLM config (Coarena primary, Groq fallback)."""

    provider: Literal["auto", "coarena", "groq"] = "auto"
    base_url: str = "https://coarena.ai/api/v1"
    model: str = "gpt-6-2-sol"
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, gt=0)
    min_delay_seconds: float = Field(default=0.2, ge=0.0)
    max_retries: int = Field(default=4, ge=0)
    context_max_chars: int = Field(default=120000, gt=0)


class TelemetryConfig(BaseModel):
    jsonl_path: str = "results/telemetry.jsonl"


class EvalConfig(BaseModel):
    dataset_path: str
    sqlite_path: str
    report_path: str
    tiers: list[TierName]


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    coarena_api_key: str = ""
    coarena_base_url: str = "https://coarena.ai/api/v1"
    groq_api_key: str = ""
    postgres_dsn: str = "postgresql://verirag:verirag@localhost:5432/verirag"
    qdrant_url: str = "http://localhost:6333"
    verirag_log_level: str = "INFO"


class VeriRAGConfig(BaseModel):
    project: ProjectConfig
    corpus: CorpusConfig
    chunking: ChunkingConfig
    qdrant: QdrantConfig
    reranker: RerankerConfig
    calculator: CalculatorConfig
    llm: LLMConfig = Field(default_factory=LLMConfig)
    groq: GroqConfig
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    eval: EvalConfig
    env: EnvSettings = Field(default_factory=EnvSettings)


def load_config(config_path: Path | str = "config.yaml") -> VeriRAGConfig:
    """Load and validate VeriRAG configuration from YAML and environment variables."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {path}")
    return VeriRAGConfig(**raw, env=EnvSettings())
