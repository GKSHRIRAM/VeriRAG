"""Groq API caller with rate-limit backoff, reasoning_format guard, and JSONL telemetry."""

from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from verirag.config import GroqModelConfig
from verirag.retrieval.reranker import RerankStatus

ABSTENTION_MESSAGE = (
    "Insufficient evidence in the indexed SEC 10-K filings to answer this question."
)


class QueryTelemetry(BaseModel):
    """Unified query telemetry schema persisted to JSONL."""

    trace_id: str
    tier: str
    retrieval_latency_ms: float
    rerank_status: RerankStatus
    rerank_latency_ms: float
    rerank_fallback_used: bool
    tool_calls_count: int
    llm_latency_ms: float
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    cited_doc_ids: list[str]


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    model_cfg: GroqModelConfig,
) -> float:
    """Compute estimated USD cost from config.yaml per-1M token pricing."""
    in_cost = (input_tokens / 1_000_000.0) * model_cfg.input_cost_per_1m_usd
    out_cost = (output_tokens / 1_000_000.0) * model_cfg.output_cost_per_1m_usd
    return round(in_cost + out_cost, 8)


def append_telemetry(telemetry: QueryTelemetry, jsonl_path: Path | str) -> None:
    """Append a single QueryTelemetry JSON object line atomically."""
    path = Path(jsonl_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(telemetry.model_dump(mode="json")) + "\n")


class GroqResponse(BaseModel):
    """Normalized Groq chat completion response."""

    content: str = ""
    tool_calls: list[dict[str, Any]] = []
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


def _is_retryable_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code in {429, 503}:
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) in {429, 503}:
        return True
    msg = str(exc).lower()
    return "429" in msg or "503" in msg or "rate limit" in msg or "service unavailable" in msg


class GroqCaller:
    """Async Groq chat-completion wrapper with pacing, retries, and reasoning guard."""

    def __init__(
        self,
        *,
        api_key: str,
        model_cfg: GroqModelConfig,
        client: Any | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.api_key = api_key
        self.model_cfg = model_cfg
        self._client = client
        self._rng = rng or random.Random()
        self._last_call_monotonic = 0.0

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. Add it to .env before running live Groq calls."
                )
            from groq import AsyncGroq

            self._client = AsyncGroq(api_key=self.api_key)
        return self._client

    async def _pace(self) -> None:
        if self.model_cfg.min_delay_seconds <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_call_monotonic
        remaining = self.model_cfg.min_delay_seconds - elapsed
        if remaining > 0:
            await asyncio.sleep(remaining)
        self._last_call_monotonic = time.monotonic()

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> GroqResponse:
        """Invoke Groq chat completion with reasoning_format guard and exponential backoff."""
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model_cfg.model,
            "messages": messages,
            "temperature": (
                self.model_cfg.temperature if temperature is None else temperature
            ),
            "max_tokens": self.model_cfg.max_tokens,
            "reasoning_format": self.model_cfg.reasoning_format,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format is not None:
            kwargs["response_format"] = response_format

        last_error: Exception | None = None
        for attempt in range(self.model_cfg.max_retries + 1):
            await self._pace()
            started = time.perf_counter()
            try:
                raw = await client.chat.completions.create(**kwargs)
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                choice_msg = raw.choices[0].message
                content = getattr(choice_msg, "content", None) or ""
                raw_tool_calls = getattr(choice_msg, "tool_calls", None) or []
                tool_calls: list[dict[str, Any]] = []
                for tc in raw_tool_calls:
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        tool_calls.append(
                            {
                                "id": getattr(tc, "id", ""),
                                "name": getattr(fn, "name", ""),
                                "arguments": getattr(fn, "arguments", "{}"),
                            }
                        )
                    elif isinstance(tc, dict):
                        tool_calls.append(tc)

                usage = getattr(raw, "usage", None)
                input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = estimate_cost_usd(input_tokens, output_tokens, self.model_cfg)
                return GroqResponse(
                    content=str(content),
                    tool_calls=tool_calls,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_ms=latency_ms,
                    estimated_cost_usd=cost,
                )
            except Exception as exc:
                last_error = exc
                if not _is_retryable_error(exc) or attempt >= self.model_cfg.max_retries:
                    raise
                base_delay = min(16.0, 0.5 * (2**attempt))
                jitter = self._rng.uniform(0.0, 0.25 * base_delay)
                await asyncio.sleep(base_delay + jitter)

        assert last_error is not None
        raise last_error
