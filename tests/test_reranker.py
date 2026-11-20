"""Async tests for the 250ms bounded-latency cross-encoder reranker."""

from __future__ import annotations

import time
from dataclasses import dataclass

from verirag.retrieval.reranker import CrossEncoderReranker


@dataclass(frozen=True)
class DummyChunk:
    chunk_id: str
    text: str
    rrf_rank: int


def _make_candidates(n: int = 8) -> list[DummyChunk]:
    return [DummyChunk(chunk_id=f"c{i}", text=f"Passage {i}", rrf_rank=i) for i in range(n)]


async def test_reranker_reorders_on_success() -> None:
    candidates = _make_candidates(6)

    def fake_scorer(_query: str, texts: list[str]) -> list[float]:
        # Reverse the order strictly
        return [float(i) for i in range(len(texts))]

    reranker = CrossEncoderReranker(timeout_ms=250, scorer=fake_scorer)
    try:
        result = await reranker.rerank("revenue", candidates, top_k=3, enabled=True)
    finally:
        reranker.close()

    assert result.rerank_status == "success"
    assert result.rerank_fallback_used is False
    assert result.rerank_latency_ms >= 0.0
    assert [c.chunk_id for c in result.chunks] == ["c5", "c4", "c3"]


async def test_reranker_timeout_falls_back_to_rrf_order() -> None:
    candidates = _make_candidates(8)

    def slow_scorer(_query: str, texts: list[str]) -> list[float]:
        time.sleep(0.65)
        return [float(len(texts) - i) for i in range(len(texts))]

    reranker = CrossEncoderReranker(timeout_ms=250, scorer=slow_scorer)
    try:
        result = await reranker.rerank("revenue", candidates, top_k=6, enabled=True)
    finally:
        reranker.close()

    assert result.rerank_status == "timeout_fallback"
    assert result.rerank_fallback_used is True
    # Windows scheduling slack around 250ms wait_for
    assert result.rerank_latency_ms < 400.0
    assert [c.chunk_id for c in result.chunks] == [f"c{i}" for i in range(6)]


async def test_reranker_error_falls_back_to_rrf_order() -> None:
    candidates = _make_candidates(5)

    def broken_scorer(_query: str, _texts: list[str]) -> list[float]:
        raise RuntimeError("ONNX session exploded")

    reranker = CrossEncoderReranker(timeout_ms=250, scorer=broken_scorer)
    try:
        result = await reranker.rerank("revenue", candidates, top_k=4, enabled=True)
    finally:
        reranker.close()

    assert result.rerank_status == "error_fallback"
    assert result.rerank_fallback_used is True
    assert [c.chunk_id for c in result.chunks] == ["c0", "c1", "c2", "c3"]


async def test_reranker_disabled_skips_scoring() -> None:
    candidates = _make_candidates(5)
    called = False

    def never_called(_query: str, _texts: list[str]) -> list[float]:
        nonlocal called
        called = True
        return []

    reranker = CrossEncoderReranker(timeout_ms=250, scorer=never_called)
    try:
        result = await reranker.rerank("revenue", candidates, top_k=3, enabled=False)
    finally:
        reranker.close()

    assert called is False
    assert result.rerank_status == "disabled"
    assert result.rerank_fallback_used is False
    assert result.rerank_latency_ms == 0.0
    assert [c.chunk_id for c in result.chunks] == ["c0", "c1", "c2"]


async def test_reranker_warmup_calls_scorer() -> None:
    calls: list[tuple[str, list[str]]] = []

    def tracking_scorer(query: str, texts: list[str]) -> list[float]:
        calls.append((query, texts))
        return [0.5 for _ in texts]

    reranker = CrossEncoderReranker(timeout_ms=250, scorer=tracking_scorer)
    try:
        latency = reranker.warmup()
    finally:
        reranker.close()

    assert latency >= 0.0
    assert len(calls) == 1
