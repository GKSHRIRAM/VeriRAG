"""Unit tests for the FastAPI web server, static UI assets, and /api/chat contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from verirag.generation.agent import ABSTENTION_MESSAGE, AgentResponse, QueryTelemetry
from verirag.retrieval.qdrant_store import RetrievedChunk, SearchFilter
from verirag.web.app import create_app


class _FakeRegistry:
    def __init__(self, docs: list[dict[str, Any]] | None = None, *, fail: bool = False) -> None:
        self._docs = docs or []
        self._fail = fail
        self._user_sources: dict[str, dict[str, Any]] = {}

    def get_active_documents(self) -> list[dict[str, Any]]:
        if self._fail:
            raise RuntimeError("Postgres unreachable")
        return list(self._docs)

    def get_user_source_by_sha256(self, file_sha256: str) -> dict[str, Any] | None:
        for src in self._user_sources.values():
            if src["file_sha256"] == file_sha256:
                return dict(src)
        return None

    def upsert_user_source(
        self,
        *,
        source_id: Any,
        title: str,
        filename: str,
        source_type: str,
        file_sha256: str,
        page_count: int,
        chunk_count: int,
    ) -> dict[str, Any]:
        row = {
            "source_id": source_id,
            "title": title,
            "filename": filename,
            "source_type": source_type,
            "file_sha256": file_sha256,
            "page_count": page_count,
            "chunk_count": chunk_count,
            "is_active": True,
        }
        self._user_sources[str(source_id)] = row
        return dict(row)

    def list_user_sources(self) -> list[dict[str, Any]]:
        if self._fail:
            raise RuntimeError("Postgres unreachable")
        return list(self._user_sources.values())

    def delete_user_source(self, source_id: Any) -> str | None:
        removed = self._user_sources.pop(str(source_id), None)
        return str(removed["file_sha256"]) if removed is not None else None


class _FakeQdrantClient:
    def __init__(self, *, exists: bool = True, fail: bool = False) -> None:
        self._exists = exists
        self._fail = fail

    def collection_exists(self, _name: str) -> bool:
        if self._fail:
            raise RuntimeError("Qdrant unreachable")
        return self._exists


class _FakeStore:
    def __init__(self, *, exists: bool = True, fail: bool = False) -> None:
        self.collection_name = "verirag_filings"
        self.client = _FakeQdrantClient(exists=exists, fail=fail)
        self.points: list[Any] = []
        self.deleted_hashes: list[str] = []

    def upsert_chunks(self, points: list[Any]) -> int:
        self.points.extend(points)
        return len(points)

    def delete_by_sha256(self, file_sha256: str) -> None:
        self.deleted_hashes.append(file_sha256)


class _FakeAgent:
    def __init__(self, answer_text: str) -> None:
        self.answer_text = answer_text
        self.last_call: dict[str, Any] = {}

    async def answer(
        self,
        question: str,
        *,
        tier: str = "tier4_full",
        filters: SearchFilter | None = None,
    ) -> AgentResponse:
        self.last_call = {"question": question, "tier": tier, "filters": filters}
        chunk = RetrievedChunk(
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
            score=0.9234,
        )
        return AgentResponse(
            answer=self.answer_text,
            citations=["[NVDA | FY2025 | Item 8 | p.52]"],
            chunks=[chunk],
            telemetry=QueryTelemetry(
                trace_id="trace-web-1",
                tier=tier,
                retrieval_latency_ms=14.2,
                rerank_status="success",
                rerank_latency_ms=118.4,
                rerank_fallback_used=False,
                tool_calls_count=1,
                llm_latency_ms=420.0,
                input_tokens=1100,
                output_tokens=120,
                estimated_cost_usd=0.000448,
                cited_doc_ids=["doc-nvda-2025"],
            ),
        )


def test_static_frontend_assets_served() -> None:
    app = create_app(
        agent=_FakeAgent("ok"),
        registry=_FakeRegistry(),
        store=_FakeStore(),
        warmup=False,
    )
    with TestClient(app) as client:
        for route in ("/", "/static/styles.css", "/static/app.js"):
            resp = client.get(route)
            assert resp.status_code == 200
        fav = client.get("/favicon.ico")
        assert fav.status_code == 200
        assert "image/svg+xml" in fav.headers["content-type"]
        assert "VeriRAG" in client.get("/").text


def test_health_and_corpus_endpoints() -> None:
    docs = [
        {
            "ticker": "NVDA",
            "sector": "Big-Tech",
            "filing_type": "10-K",
            "fiscal_year": 2025,
            "chunk_count": 42,
            "updated_at": "2026-11-30T10:00:00+00:00",
        }
    ]
    app = create_app(
        agent=_FakeAgent("ok"),
        registry=_FakeRegistry(docs=docs),
        store=_FakeStore(exists=True),
        warmup=False,
    )
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["postgres_ok"] is True
        assert health["qdrant_ok"] is True
        assert health["active_documents_count"] == 1
        assert "NVDA" in health["tickers"]
        assert "tier4_full" in health["tiers"]

        corpus = client.get("/api/corpus").json()
        assert corpus["postgres_ok"] is True
        assert len(corpus["documents"]) == 1
        assert corpus["documents"][0]["ticker"] == "NVDA"
        assert corpus["documents"][0]["chunk_count"] == 42


def test_health_handles_offline_services_gracefully() -> None:
    app = create_app(
        agent=_FakeAgent("ok"),
        registry=_FakeRegistry(fail=True),
        store=_FakeStore(fail=True),
        warmup=False,
    )
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["postgres_ok"] is False
        assert data["qdrant_ok"] is False

        corpus = client.get("/api/corpus").json()
        assert corpus["postgres_ok"] is False
        assert corpus["documents"] == []


def test_chat_returns_citations_sources_and_forwards_filters() -> None:
    fake_agent = _FakeAgent(
        "NVIDIA YoY revenue growth was 114.20% [NVDA | FY2025 | Item 8 | p.52]."
    )
    app = create_app(
        agent=fake_agent,
        registry=_FakeRegistry(),
        store=_FakeStore(),
        warmup=False,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/chat",
            json={
                "question": "What was NVDA's YoY revenue growth?",
                "tier": "tier3_hybrid_calc",
                "ticker": "nvda",
                "fiscal_year": 2025,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["abstained"] is False
        assert body["citations"] == ["[NVDA | FY2025 | Item 8 | p.52]"]
        assert len(body["sources"]) == 1
        src = body["sources"][0]
        assert src["citation"] == "[NVDA | FY2025 | Item 8 | p.52]"
        assert src["chunk_type"] == "table"
        assert src["unit_hint"] == "in millions"
        assert body["telemetry"]["rerank_status"] == "success"
        assert body["telemetry"]["tool_calls_count"] == 1

        assert fake_agent.last_call["tier"] == "tier3_hybrid_calc"
        flt = fake_agent.last_call["filters"]
        assert flt.ticker == "NVDA"
        assert flt.fiscal_year == 2025


def test_chat_abstention_flag_and_validation_errors() -> None:
    app = create_app(
        agent=_FakeAgent(ABSTENTION_MESSAGE),
        registry=_FakeRegistry(),
        store=_FakeStore(),
        warmup=False,
    )
    with TestClient(app) as client:
        abstain_resp = client.post("/api/chat", json={"question": "AAPL FY2025 revenue?"})
        assert abstain_resp.status_code == 200
        assert abstain_resp.json()["abstained"] is True

        blank_resp = client.post("/api/chat", json={"question": "   "})
        assert blank_resp.status_code == 422

        bad_tier = client.post(
            "/api/chat",
            json={"question": "Valid question?", "tier": "tier99_fake"},
        )
        assert bad_tier.status_code == 422


def test_chat_returns_503_when_require_llm_and_groq_key_missing(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("COARENA_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_replace_me")
    cfg_copy = tmp_path / "config.yaml"
    cfg_copy.write_text(Path("config.yaml").read_text(encoding="utf-8"), encoding="utf-8")

    app = create_app(
        config_path=cfg_copy,
        registry=_FakeRegistry(),
        store=_FakeStore(),
        warmup=False,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/chat",
            json={"question": "NVDA FY2025 revenue?", "require_llm": True},
        )
        assert resp.status_code == 503
        assert resp.json()["error"] == "api_key_missing"


def test_chat_retrieval_only_mode_without_groq_key(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    from verirag.retrieval.reranker import RerankResult

    class _RetrievalStore(_FakeStore):
        def retrieve(self, _q: str, **_kwargs: Any) -> tuple[list[RetrievedChunk], float]:
            return [
                RetrievedChunk(
                    chunk_id="chunk-ro-1",
                    doc_id="doc-nvda-2025",
                    ticker="NVDA",
                    cik="0001045810",
                    sector="Big-Tech",
                    filing_type="10-K",
                    fiscal_year=2025,
                    section="Item 8",
                    page_num=1,
                    chunk_type="table",
                    unit_hint="in millions",
                    file_sha256="e" * 64,
                    text="| Total Revenue | 130,497.00 | 60,922.00 |",
                    score=0.89,
                )
            ], 9.5

    class _StubEmbedder:
        def embed_dense(self, texts: list[str]) -> list[list[float]]:
            return [[0.1] * 384 for _ in texts]

        def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
            return [([1], [1.0]) for _ in texts]

    class _StubReranker:
        async def rerank(
            self,
            _q: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int = 6,
            enabled: bool = True,
        ) -> RerankResult:
            return RerankResult(
                chunks=candidates[:top_k],
                rerank_status="success" if enabled else "disabled",
                rerank_latency_ms=31.0 if enabled else 0.0,
                rerank_fallback_used=False,
            )

    monkeypatch.setenv("COARENA_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    telemetry_path = tmp_path / "telemetry.jsonl"
    cfg_text = (
        Path("config.yaml")
        .read_text(encoding="utf-8")
        .replace(
            'jsonl_path: "results/telemetry.jsonl"',
            f'jsonl_path: "{telemetry_path.as_posix()}"',
        )
    )
    cfg_copy = tmp_path / "config.yaml"
    cfg_copy.write_text(cfg_text, encoding="utf-8")

    app = create_app(
        config_path=cfg_copy,
        registry=_FakeRegistry(),
        store=_RetrievalStore(),
        embedder=_StubEmbedder(),
        reranker=_StubReranker(),
        warmup=False,
    )
    with TestClient(app) as client:
        resp = client.post("/api/chat", json={"question": "NVDA FY2025 revenue?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == "retrieval_only"
        assert body["abstained"] is False
        assert body["citations"] == ["[NVDA | FY2025 | Item 8 | p.1]"]
        assert len(body["sources"]) == 1
        assert body["telemetry"]["llm_latency_ms"] == 0.0
        assert body["telemetry"]["estimated_cost_usd"] == 0.0


def test_universal_source_upload_dedupe_paste_list_and_delete() -> None:
    class _StubEmbedder:
        def embed_dense(self, texts: list[str]) -> list[list[float]]:
            return [[0.1] * 384 for _ in texts]

        def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
            return [([1], [1.0]) for _ in texts]

    registry = _FakeRegistry(
        docs=[
            {
                "doc_id": "11111111-1111-1111-1111-111111111111",
                "ticker": "NVDA",
                "sector": "Big-Tech",
                "filing_type": "10-K",
                "fiscal_year": 2025,
                "chunk_count": 212,
            }
        ]
    )
    store = _FakeStore()
    fake_agent = _FakeAgent("ok")
    app = create_app(
        agent=fake_agent,
        registry=registry,
        store=store,
        embedder=_StubEmbedder(),
        warmup=False,
    )
    with TestClient(app) as client:
        # Unsupported file extension rejected cleanly
        bad = client.post(
            "/api/sources/upload",
            files={"file": ("malware.exe", b"abc", "application/octet-stream")},
        )
        assert bad.status_code == 400
        assert bad.json()["error"] == "unsupported_file_type"

        # Upload Markdown file
        md_bytes = b"# Notes\n\nUniversal RAG works on any document."
        up1 = client.post(
            "/api/sources/upload",
            files={"file": ("my_notes.md", md_bytes, "text/markdown")},
            data={"title": "My Notes"},
        )
        assert up1.status_code == 200
        assert up1.json()["status"] == "indexed"
        doc_id = up1.json()["source"]["doc_id"]
        assert up1.json()["source"]["title"] == "My Notes"
        assert len(store.points) == 1

        # Re-uploading identical bytes returns duplicate without double-indexing
        up2 = client.post(
            "/api/sources/upload",
            files={"file": ("my_notes.md", md_bytes, "text/markdown")},
        )
        assert up2.status_code == 200
        assert up2.json()["status"] == "duplicate"
        assert len(store.points) == 1

        # Pasted text note
        pasted = client.post(
            "/api/sources/text",
            json={"title": "Standup", "content": "Ship Coarena integration today."},
        )
        assert pasted.status_code == 200
        assert pasted.json()["status"] == "indexed"

        # Unified /api/sources exposes ONLY user uploads (no hardcoded SEC 10-K filings)
        listing = client.get("/api/sources").json()["sources"]
        assert len(listing) == 2
        assert all(s["kind"] == "upload" for s in listing)
        assert not any("NVDA" in s["title"] for s in listing)

        # Default web /api/chat scopes strictly to User-Upload when no filters passed
        chat_resp = client.post("/api/chat", json={"question": "Summarize my notes"})
        assert chat_resp.status_code == 200
        assert fake_agent.last_call["filters"].sector == "User-Upload"

        # Delete user upload removes row + Qdrant points
        deleted = client.delete(f"/api/sources/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert len(store.deleted_hashes) == 1


async def test_openai_compatible_caller_coarena_and_feedback(monkeypatch: Any) -> None:
    import httpx

    from verirag.generation.agent import OpenAICompatibleCaller

    captured_payloads: list[dict[str, Any]] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        if request.url.path.endswith("/chat/completions"):
            attempts += 1
            if attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": "slow"})
            import json as _json

            captured_payloads.append(_json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "id": "resp_coarena_123",
                    "model": "gpt-6-2-sol",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Synthesized answer [My Notes | Notes | p.1].",
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 24},
                },
            )
        if request.url.path.endswith("/feedback"):
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as async_client:
        caller = OpenAICompatibleCaller(
            api_key="co_test_key",
            base_url="https://coarena.ai/api/v1",
            model="gpt-6-2-sol",
            min_delay_seconds=0.0,
            max_retries=2,
            http_client=async_client,
        )
        resp = await caller.complete(
            messages=[{"role": "user", "content": "Summarize"}],
            model_override="gpt-6-luna",
        )
        assert attempts == 2
        assert resp.response_id == "resp_coarena_123"
        assert resp.model == "gpt-6-2-sol"
        assert captured_payloads[0]["model"] == "gpt-6-luna"

        monkeypatch.setenv("COARENA_API_KEY", "co_test_key")
        app = create_app(
            agent=_FakeAgent("ok"),
            registry=_FakeRegistry(),
            store=_FakeStore(),
            warmup=False,
            feedback_client=async_client,
        )
        with TestClient(app) as client:
            fb = client.post(
                "/api/feedback",
                json={"response_id": "resp_coarena_123", "rating": "up"},
            )
            assert fb.status_code == 200
            assert fb.json()["ok"] is True
            assert fb.json()["rating"] == 1
