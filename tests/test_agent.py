"""Unit tests for VeriRAGAgent tier isolation, tool loop, abstention, and backoff."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from verirag.config import load_config
from verirag.generation.agent import (
    ABSTENTION_MESSAGE,
    TIER_CONFIGS,
    GroqCaller,
    GroqResponse,
    VeriRAGAgent,
)
from verirag.retrieval.qdrant_store import RetrievedChunk
from verirag.retrieval.reranker import RerankResult


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-1",
        doc_id="doc-nvda-2025",
        ticker="NVDA",
        cik="0001045810",
        sector="Big-Tech",
        filing_type="10-K",
        fiscal_year=2025,
        section="Item 8",
        page_num=52,
        chunk_type="table",
        unit_hint="in millions",
        file_sha256="a" * 64,
        text="| Total Revenue | 130,497 | 60,922 |",
        score=0.91,
    )


class _StubStore:
    def __init__(self) -> None:
        self.modes: list[str] = []

    def retrieve(
        self,
        _query: str,
        *,
        mode: str,
        **_kwargs: Any,
    ) -> tuple[list[RetrievedChunk], float]:
        self.modes.append(mode)
        return [_sample_chunk()], 12.5


class _StubReranker:
    def __init__(self) -> None:
        self.enabled_flags: list[bool] = []

    async def rerank(
        self,
        _query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 6,
        enabled: bool = True,
    ) -> RerankResult:
        self.enabled_flags.append(enabled)
        return RerankResult(
            chunks=candidates[:top_k],
            rerank_status="success" if enabled else "disabled",
            rerank_latency_ms=42.0 if enabled else 0.0,
            rerank_fallback_used=False,
        )


class _StubCaller:
    def __init__(self, responses: list[GroqResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **_kwargs: Any,
    ) -> GroqResponse:
        self.calls.append({"messages": list(messages), "tools": tools})
        return self.responses.pop(0)


async def test_four_tier_single_variable_isolation(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    assert TIER_CONFIGS["tier1_dense_only"].retrieval_mode == "dense"
    assert TIER_CONFIGS["tier1_dense_only"].calculator is False
    assert TIER_CONFIGS["tier1_dense_only"].rerank_enabled is False

    assert TIER_CONFIGS["tier2_dense_calc"].retrieval_mode == "dense"
    assert TIER_CONFIGS["tier2_dense_calc"].calculator is True
    assert TIER_CONFIGS["tier2_dense_calc"].rerank_enabled is False

    assert TIER_CONFIGS["tier3_hybrid_calc"].retrieval_mode == "hybrid"
    assert TIER_CONFIGS["tier3_hybrid_calc"].calculator is True
    assert TIER_CONFIGS["tier3_hybrid_calc"].rerank_enabled is False

    assert TIER_CONFIGS["tier4_full"].retrieval_mode == "hybrid"
    assert TIER_CONFIGS["tier4_full"].calculator is True
    assert TIER_CONFIGS["tier4_full"].rerank_enabled is True

    telemetry_path = tmp_path / "telemetry.jsonl"
    for tier in cfg.eval.tiers:
        store = _StubStore()
        reranker = _StubReranker()
        caller = _StubCaller(
            [
                GroqResponse(
                    content="Revenue was $130,497M [NVDA | FY2025 | Item 8 | p.52].",
                    input_tokens=100,
                    output_tokens=20,
                    latency_ms=150.0,
                    estimated_cost_usd=0.0001,
                )
            ]
        )
        agent = VeriRAGAgent(
            cfg=cfg,
            store=store,
            embedder=None,
            reranker=reranker,
            caller=caller,  # type: ignore[arg-type]
            telemetry_path=telemetry_path,
        )
        resp = await agent.answer("What was NVDA FY2025 revenue?", tier=tier)
        assert store.modes == [TIER_CONFIGS[tier].retrieval_mode]
        assert reranker.enabled_flags == [TIER_CONFIGS[tier].rerank_enabled]
        assert (caller.calls[0]["tools"] is not None) is TIER_CONFIGS[tier].calculator
        user_msg = caller.calls[0]["messages"][1]["content"]
        assert "<retrieved_filing_context>" in user_msg
        assert "</retrieved_filing_context>" in user_msg
        assert resp.citations == ["[NVDA | FY2025 | Item 8 | p.52]"]

    lines = telemetry_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    first_record = json.loads(lines[0])
    assert set(first_record.keys()) == {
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


async def test_multi_turn_calculator_tool_loop_executes_safely(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    caller = _StubCaller(
        [
            GroqResponse(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "calculate_expression",
                        "arguments": json.dumps(
                            {
                                "expression": "(130497 - 60922) / 60922 * 100",
                                "unit_label": "%",
                            }
                        ),
                    }
                ],
                input_tokens=200,
                output_tokens=30,
                latency_ms=100.0,
                estimated_cost_usd=0.0001,
            ),
            GroqResponse(
                content="YoY growth was 114.20% [NVDA | FY2025 | Item 8 | p.52].",
                input_tokens=260,
                output_tokens=25,
                latency_ms=120.0,
                estimated_cost_usd=0.00012,
            ),
        ]
    )
    agent = VeriRAGAgent(
        cfg=cfg,
        store=_StubStore(),
        embedder=None,
        reranker=_StubReranker(),
        caller=caller,  # type: ignore[arg-type]
        telemetry_path=tmp_path / "telemetry.jsonl",
    )
    resp = await agent.answer("Compute NVDA YoY revenue growth", tier="tier4_full")
    assert resp.telemetry.tool_calls_count == 1
    assert resp.telemetry.input_tokens == 460
    assert resp.telemetry.output_tokens == 55
    assert resp.telemetry.llm_latency_ms == 220.0
    assert "114.20%" in resp.answer

    tool_msg = next(m for m in caller.calls[1]["messages"] if m["role"] == "tool")
    tool_payload = json.loads(tool_msg["content"])
    assert abs(tool_payload["result"] - 114.2034) < 0.01


async def test_abstention_returned_on_empty_completion(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    caller = _StubCaller([GroqResponse(content="", input_tokens=50, output_tokens=0)])
    agent = VeriRAGAgent(
        cfg=cfg,
        store=_StubStore(),
        embedder=None,
        reranker=_StubReranker(),
        caller=caller,  # type: ignore[arg-type]
        telemetry_path=tmp_path / "telemetry.jsonl",
    )
    resp = await agent.answer("Unknown FY2026 metric", tier="tier4_full")
    assert resp.answer == ABSTENTION_MESSAGE


async def test_groq_caller_retries_on_429_and_passes_reasoning_format() -> None:
    cfg = load_config("config.yaml").groq.generator.model_copy(
        update={"min_delay_seconds": 0.0, "max_retries": 2}
    )

    class _RateLimitError(Exception):
        status_code = 429

    attempts = 0
    seen_kwargs: list[dict[str, Any]] = []

    async def _fake_create(**kwargs: Any) -> Any:
        nonlocal attempts
        seen_kwargs.append(kwargs)
        attempts += 1
        if attempts == 1:
            raise _RateLimitError("HTTP 429 rate limit")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK", tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create))
    )
    caller = GroqCaller(api_key="test", model_cfg=cfg, client=fake_client)
    resp = await caller.complete(messages=[{"role": "user", "content": "hi"}])
    assert attempts == 2
    assert resp.content == "OK"
    assert seen_kwargs[0]["reasoning_format"] == "hidden"


async def test_groq_caller_omits_reasoning_format_when_none_and_caps_context() -> None:
    from verirag.generation.agent import format_untrusted_context

    cfg = load_config("config.yaml").groq.generator.model_copy(
        update={"min_delay_seconds": 0.0, "reasoning_format": None}
    )
    seen_kwargs: list[dict[str, Any]] = []

    async def _fake_create(**kwargs: Any) -> Any:
        seen_kwargs.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK", tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create))
    )
    caller = GroqCaller(api_key="test", model_cfg=cfg, client=fake_client)
    await caller.complete(messages=[{"role": "user", "content": "hi"}])
    assert "reasoning_format" not in seen_kwargs[0]

    huge_chunks = [
        _sample_chunk().model_copy(update={"chunk_id": f"c{i}", "text": "A" * 6000})
        for i in range(6)
    ]
    ctx = format_untrusted_context(huge_chunks, max_total_chars=16000)
    assert len(ctx) <= 16500
    assert "<retrieved_filing_context>" in ctx
    assert "</retrieved_filing_context>" in ctx
