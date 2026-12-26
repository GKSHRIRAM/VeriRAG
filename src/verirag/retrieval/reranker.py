"""ONNX INT8 cross-encoder reranker with 250ms offloaded timeout cap and RRF fallback."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from pydantic import BaseModel

RerankStatus = Literal["success", "timeout_fallback", "error_fallback", "disabled"]

# Map Hugging Face cross-encoder IDs to FastEmbed ONNX model IDs
_FASTEMBED_MODEL_ALIASES: dict[str, str] = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2",
}


class RerankResult(BaseModel):
    """Result envelope with canonical reranker SLA telemetry fields."""

    chunks: list[Any]
    rerank_status: RerankStatus
    rerank_latency_ms: float
    rerank_fallback_used: bool


def _resolve_fastembed_model(model_name: str) -> str:
    return _FASTEMBED_MODEL_ALIASES.get(model_name, model_name)


class CrossEncoderReranker:
    """Thread-offloaded cross-encoder reranker enforcing a hard timeout ceiling."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        timeout_ms: int = 250,
        max_workers: int = 2,
        threads: int = 1,
        scorer: Callable[[str, list[str]], list[float]] | None = None,
    ) -> None:
        self.model_name = model_name
        self.fastembed_model_name = _resolve_fastembed_model(model_name)
        self.timeout_ms = timeout_ms
        self.threads = max(1, threads)
        self._scorer = scorer
        self._model: Any | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="verirag-rerank",
        )

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(
                model_name=self.fastembed_model_name,
                threads=self.threads,
            )
        return self._model

    def _score_sync(self, query: str, texts: list[str]) -> list[float]:
        if self._scorer is not None:
            return [float(s) for s in self._scorer(query, texts)]
        model = self._get_model()
        return [float(score) for score in model.rerank(query, texts)]

    def warmup(self) -> float:
        """Pre-warm the ONNX cross-encoder session at startup and return latency_ms."""
        started = time.perf_counter()
        self._score_sync("revenue growth", ["Total revenue in millions for fiscal year 2025."])
        return round((time.perf_counter() - started) * 1000.0, 2)

    def close(self) -> None:
        """Shutdown the bounded reranker worker pool without blocking on hung calls."""
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def rerank(
        self,
        query: str,
        candidates: Sequence[Any],
        *,
        top_k: int = 6,
        enabled: bool = True,
        text_getter: Callable[[Any], str] | None = None,
    ) -> RerankResult:
        """Rerank candidates inside a worker thread capped at timeout_ms."""
        items = list(candidates)
        baseline = items[:top_k]

        if not enabled:
            return RerankResult(
                chunks=baseline,
                rerank_status="disabled",
                rerank_latency_ms=0.0,
                rerank_fallback_used=False,
            )

        if not items:
            return RerankResult(
                chunks=[],
                rerank_status="success",
                rerank_latency_ms=0.0,
                rerank_fallback_used=False,
            )

        getter = text_getter or (lambda c: getattr(c, "text", str(c)))
        texts = [getter(item) for item in items]
        timeout_sec = self.timeout_ms / 1000.0
        started = time.perf_counter()

        try:
            loop = asyncio.get_running_loop()
            scores = await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._score_sync, query, texts),
                timeout=timeout_sec,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if len(scores) != len(items):
                raise ValueError(
                    f"Reranker returned {len(scores)} scores for {len(items)} candidates."
                )
            ranked = [
                item
                for item, _score in sorted(
                    zip(items, scores, strict=True),
                    key=lambda pair: pair[1],
                    reverse=True,
                )
            ]
            return RerankResult(
                chunks=ranked[:top_k],
                rerank_status="success",
                rerank_latency_ms=round(elapsed_ms, 2),
                rerank_fallback_used=False,
            )
        except TimeoutError:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return RerankResult(
                chunks=baseline,
                rerank_status="timeout_fallback",
                rerank_latency_ms=round(elapsed_ms, 2),
                rerank_fallback_used=True,
            )
        except Exception:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return RerankResult(
                chunks=baseline,
                rerank_status="error_fallback",
                rerank_latency_ms=round(elapsed_ms, 2),
                rerank_fallback_used=True,
            )
