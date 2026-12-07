"""FastAPI backend for VeriRAG: universal NotebookLM-style RAG + Coarena Free API."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

import httpx
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from verirag.config import TierName, VeriRAGConfig, load_config
from verirag.db.registry import DocumentRegistry
from verirag.eval.judge import is_abstention
from verirag.generation.agent import (
    TIER_CONFIGS,
    UNIVERSAL_ABSTENTION_MESSAGE,
    GroqCaller,
    OpenAICompatibleCaller,
    QueryTelemetry,
    VeriRAGAgent,
    append_telemetry,
)
from verirag.ingest.indexer import HybridEmbedder
from verirag.ingest.universal_parser import (
    MAX_UPLOAD_BYTES,
    SUPPORTED_EXTENSIONS,
    UniversalChunk,
    clean_source_title,
    compute_bytes_sha256,
    parse_pasted_text,
    parse_uploaded_document,
)
from verirag.retrieval.qdrant_store import (
    ChunkPoint,
    QdrantHybridStore,
    RetrievedChunk,
    SearchFilter,
)
from verirag.retrieval.reranker import CrossEncoderReranker

STATIC_DIR = Path(__file__).with_name("static")

_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">'
    '<path d="M4 6.5L12 3l8 3.5v6.2c0 4.6-3.4 7.7-8 9.3-4.6-1.6-8-4.7-8-9.3V6.5z" '
    'stroke="#18181b" stroke-width="1.8" stroke-linejoin="round" fill="#f7f7f5"/>'
    '<path d="M8.5 12.2l2.3 2.3 4.7-4.8" stroke="#1a56c4" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

_FALLBACK_COARENA_MODELS: tuple[dict[str, Any], ...] = (
    {"id": "gpt-6-2-sol", "display_name": "GPT-6.2 Sol", "context_length": 1050000},
    {"id": "gpt-6-1-sol", "display_name": "GPT-6.1 Sol", "context_length": 1050000},
    {"id": "gpt-6-1-terra", "display_name": "GPT-6.1 Terra", "context_length": 1050000},
    {"id": "gpt-6-luna", "display_name": "GPT-6 Luna", "context_length": 1050000},
    {"id": "gpt-6-astra", "display_name": "GPT-6 Astra", "context_length": 1050000},
)
_MODELS_CACHE_TTL_SECONDS = 300.0


class ChatRequest(BaseModel):
    """Incoming chat query payload."""

    question: str = Field(min_length=1, max_length=4000)
    tier: TierName = "tier4_full"
    doc_ids: list[str] | None = None
    model: str | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    sector: str | None = None
    section: str | None = None
    require_llm: bool = False


class PasteSourceRequest(BaseModel):
    """Payload to ingest pasted text/notes as a NotebookLM source."""

    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=500000)


class FeedbackRequest(BaseModel):
    """Coarena completion rating payload."""

    response_id: str = Field(min_length=1, max_length=200)
    rating: Literal["up", "down", 1, -1]
    comment: str | None = Field(default=None, max_length=500)


class SourcePassage(BaseModel):
    """Provenance passage exposed to the frontend source inspector."""

    index: int
    citation: str
    chunk_id: str
    doc_id: str
    ticker: str
    sector: str
    filing_type: str
    fiscal_year: int
    section: str
    page_num: int
    chunk_type: str
    unit_hint: str | None = None
    source_title: str | None = None
    score: float
    text: str


class ChatResponse(BaseModel):
    """Grounded chat response with clickable citations, sources, and telemetry."""

    answer: str
    mode: Literal["llm", "retrieval_only"] = "llm"
    provider: str = "retrieval_only"
    model: str = ""
    response_id: str | None = None
    abstained: bool
    citations: list[str]
    sources: list[SourcePassage]
    telemetry: QueryTelemetry


def _is_key_configured(api_key: str) -> bool:
    cleaned = api_key.strip()
    return bool(cleaned) and cleaned not in {"replace_me", "gsk_replace_me"}


def _resolve_provider(cfg: VeriRAGConfig) -> tuple[str, str]:
    """Return (active_provider, active_model) based on configured keys and llm.provider."""
    coarena_key = cfg.env.coarena_api_key
    groq_key = cfg.env.groq_api_key
    coarena_ok = _is_key_configured(coarena_key)
    groq_ok = _is_key_configured(groq_key)

    pref = cfg.llm.provider
    if pref == "coarena" and coarena_ok:
        return "coarena", cfg.llm.model
    if pref == "groq" and groq_ok:
        return "groq", cfg.groq.generator.model
    if pref == "auto":
        if coarena_ok:
            return "coarena", cfg.llm.model
        if groq_ok:
            return "groq", cfg.groq.generator.model
    return "retrieval_only", ""


def _chunk_to_source(index: int, chunk: RetrievedChunk) -> SourcePassage:
    return SourcePassage(
        index=index,
        citation=chunk.format_citation(),
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        ticker=chunk.ticker,
        sector=chunk.sector,
        filing_type=chunk.filing_type,
        fiscal_year=chunk.fiscal_year,
        section=chunk.section,
        page_num=chunk.page_num,
        chunk_type=chunk.chunk_type,
        unit_hint=chunk.unit_hint,
        source_title=chunk.source_title,
        score=round(chunk.score, 4),
        text=chunk.text,
    )


def _normalize_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _format_retrieval_only_answer(chunks: list[RetrievedChunk]) -> str:
    """Render a clean, factual summary directly from retrieved document passages."""
    if not chunks:
        return UNIVERSAL_ABSTENTION_MESSAGE
    lines = [
        "Showing top matching passages directly from hybrid retrieval "
        "(add `COARENA_API_KEY` or `GROQ_API_KEY` in `.env` for synthesized answers and math):",
        "",
    ]
    for chunk in chunks[:4]:
        citation = chunk.format_citation()
        preview = chunk.text.strip()
        if len(preview) > 520:
            preview = f"{preview[:520].rstrip()}…"
        lines.append(f"**Source** {citation}")
        lines.append("")
        lines.append(preview)
        lines.append("")
    return "\n".join(lines).strip()


def _universal_chunks_to_points(
    chunks: list[UniversalChunk],
    embedder: Any,
) -> list[ChunkPoint]:
    texts = [c.text for c in chunks]
    dense_vecs = embedder.embed_dense(texts)
    sparse_vecs = embedder.embed_sparse(texts)
    points: list[ChunkPoint] = []
    for chunk, dense, (indices, values) in zip(chunks, dense_vecs, sparse_vecs, strict=True):
        points.append(
            ChunkPoint(
                chunk_id=str(chunk.chunk_id),
                dense_vector=dense,
                sparse_indices=indices,
                sparse_values=values,
                payload=chunk.to_payload(),
            )
        )
    return points


def create_app(
    config_path: Path | str = "config.yaml",
    *,
    agent: Any | None = None,
    registry: Any | None = None,
    store: Any | None = None,
    embedder: Any | None = None,
    reranker: Any | None = None,
    warmup: bool = True,
    feedback_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create the FastAPI application serving the universal VeriRAG NotebookLM UI and API."""
    cfg: VeriRAGConfig = load_config(config_path)
    coarena_base_url = (cfg.env.coarena_base_url or cfg.llm.base_url).rstrip("/")

    state: dict[str, Any] = {
        "cfg": cfg,
        "agent": agent,
        "registry": registry,
        "store": store,
        "embedder": embedder,
        "reranker": reranker,
        "owns_reranker": False,
        "injected_agent": agent is not None,
        "models_cache": None,
        "models_cache_at": 0.0,
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if state["registry"] is None:
            state["registry"] = DocumentRegistry(cfg.env.postgres_dsn)
        if state["store"] is None:
            state["store"] = QdrantHybridStore(
                url=cfg.env.qdrant_url,
                collection_name=cfg.qdrant.collection_name,
                dense_dim=cfg.qdrant.dense_dim,
            )
        if state["embedder"] is None:
            state["embedder"] = HybridEmbedder(
                dense_model=cfg.qdrant.dense_model,
                sparse_model=cfg.qdrant.sparse_model,
            )
        if state["reranker"] is None:
            local_reranker = CrossEncoderReranker(
                model_name=cfg.reranker.model,
                timeout_ms=cfg.reranker.timeout_ms,
            )
            if warmup and cfg.reranker.warmup_on_start:
                with suppress(Exception):
                    local_reranker.warmup()
            state["reranker"] = local_reranker
            state["owns_reranker"] = True

        provider, active_model = _resolve_provider(cfg)
        state["provider"] = "injected" if state["injected_agent"] else provider
        state["active_model"] = active_model

        if state["agent"] is None:
            if provider == "coarena":
                caller: Any = OpenAICompatibleCaller(
                    api_key=cfg.env.coarena_api_key,
                    base_url=coarena_base_url,
                    model=cfg.llm.model,
                    temperature=cfg.llm.temperature,
                    max_tokens=cfg.llm.max_tokens,
                    min_delay_seconds=cfg.llm.min_delay_seconds,
                    max_retries=cfg.llm.max_retries,
                )
                context_max_chars = cfg.llm.context_max_chars
            else:
                caller = GroqCaller(
                    api_key=cfg.env.groq_api_key,
                    model_cfg=cfg.groq.generator,
                )
                context_max_chars = 16000

            state["agent"] = VeriRAGAgent(
                cfg=cfg,
                store=state["store"],
                embedder=state["embedder"],
                reranker=state["reranker"],
                caller=caller,
                context_max_chars=context_max_chars,
            )
        try:
            yield
        finally:
            if state["owns_reranker"] and state["reranker"] is not None:
                state["reranker"].close()

    app = FastAPI(
        title="VeriRAG",
        version=cfg.project.version,
        description="Universal NotebookLM-style grounded RAG with citations and source inspection.",
        lifespan=lifespan,
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(content=_FAVICON_SVG, media_type="image/svg+xml")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        active_registry = state["registry"]
        active_store = state["store"]
        postgres_ok = False
        qdrant_ok = False
        active_docs_count = 0
        user_sources_count = 0

        if active_registry is not None:
            try:
                active_docs_count = len(active_registry.get_active_documents())
                postgres_ok = True
                if hasattr(active_registry, "list_user_sources"):
                    with suppress(Exception):
                        user_sources_count = len(active_registry.list_user_sources())
            except Exception:
                postgres_ok = False

        if active_store is not None:
            try:
                qdrant_ok = bool(
                    active_store.client.collection_exists(active_store.collection_name)
                )
            except Exception:
                qdrant_ok = False

        coarena_ok = _is_key_configured(cfg.env.coarena_api_key)
        groq_ok = _is_key_configured(cfg.env.groq_api_key)
        provider, active_model = _resolve_provider(cfg)

        return {
            "status": "ok",
            "postgres_ok": postgres_ok,
            "qdrant_ok": qdrant_ok,
            "coarena_configured": coarena_ok,
            "groq_configured": groq_ok,
            "active_provider": provider,
            "active_model": active_model,
            "active_documents_count": active_docs_count,
            "user_sources_count": user_sources_count,
            "sources_count": user_sources_count,
            "tickers": list(cfg.corpus.tickers),
            "fiscal_years": list(cfg.corpus.fiscal_years),
            "tiers": list(cfg.eval.tiers),
            "generator_model": active_model or cfg.groq.generator.model,
        }

    @app.get("/api/models")
    async def list_models() -> dict[str, Any]:
        provider, active_model = _resolve_provider(cfg)
        if provider == "groq":
            return {
                "provider": "groq",
                "default_model": cfg.groq.generator.model,
                "models": [
                    {
                        "id": cfg.groq.generator.model,
                        "display_name": cfg.groq.generator.model,
                        "context_length": 128000,
                    },
                    {
                        "id": "openai/gpt-oss-20b",
                        "display_name": "openai/gpt-oss-20b",
                        "context_length": 128000,
                    },
                ],
            }

        now = time.monotonic()
        cached = state["models_cache"]
        if cached is not None and (now - state["models_cache_at"]) < _MODELS_CACHE_TTL_SECONDS:
            return {
                "provider": provider,
                "default_model": cfg.llm.model,
                "models": cached,
            }

        models_list: list[dict[str, Any]] = list(_FALLBACK_COARENA_MODELS)
        with suppress(Exception):
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(f"{coarena_base_url}/models")
                if resp.status_code == 200:
                    raw_models = resp.json().get("data", [])
                    active = [
                        {
                            "id": str(m["id"]),
                            "display_name": str(m.get("display_name") or m["id"]),
                            "context_length": int(m.get("context_length") or 0),
                        }
                        for m in raw_models
                        if m.get("lifecycle", "active") == "active"
                    ]
                    if active:
                        models_list = active

        state["models_cache"] = models_list
        state["models_cache_at"] = now
        return {
            "provider": provider,
            "default_model": active_model or cfg.llm.model,
            "models": models_list,
        }

    @app.get("/api/corpus")
    def corpus() -> dict[str, Any]:
        active_registry = state["registry"]
        if active_registry is None:
            return {"documents": [], "postgres_ok": False}
        try:
            raw_docs = active_registry.get_active_documents()
        except Exception:
            return {"documents": [], "postgres_ok": False}

        documents = [
            {
                "ticker": str(doc.get("ticker", "")),
                "sector": str(doc.get("sector", "")),
                "filing_type": str(doc.get("filing_type", "")),
                "fiscal_year": int(doc.get("fiscal_year", 0)),
                "chunk_count": int(doc.get("chunk_count", 0)),
                "updated_at": str(doc["updated_at"]) if doc.get("updated_at") else None,
            }
            for doc in raw_docs
        ]
        return {"documents": documents, "postgres_ok": True}

    @app.get("/api/sources")
    def list_sources() -> dict[str, Any]:
        """Return only user-uploaded universal sources (no hardcoded SEC 10-K clutter)."""
        active_registry = state["registry"]
        if active_registry is None:
            return {"sources": [], "postgres_ok": False}
        sources: list[dict[str, Any]] = []
        try:
            if hasattr(active_registry, "list_user_sources"):
                for u in active_registry.list_user_sources():
                    sources.append(
                        {
                            "doc_id": str(u["source_id"]),
                            "title": str(u["title"]),
                            "filename": str(u["filename"]),
                            "source_type": str(u["source_type"]).upper(),
                            "kind": "upload",
                            "chunk_count": int(u.get("chunk_count", 0)),
                            "page_count": int(u.get("page_count", 1)),
                            "sector": "User-Upload",
                        }
                    )
        except Exception:
            return {"sources": [], "postgres_ok": False}
        return {"sources": sources, "postgres_ok": True}

    @app.post("/api/sources/upload")
    async def upload_source(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
    ) -> Any:
        filename = file.filename or "document.txt"
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "unsupported_file_type",
                    "detail": (
                        f"Unsupported file type '{ext}'. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"
                    ),
                },
            )

        data = await file.read()
        if not data:
            return JSONResponse(
                status_code=400,
                content={"error": "empty_file", "detail": "Uploaded file is empty."},
            )
        if len(data) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={
                    "error": "file_too_large",
                    "detail": "Maximum upload size is 25 MB.",
                },
            )

        file_sha256 = compute_bytes_sha256(data)
        active_registry = state["registry"]
        active_store = state["store"]
        active_embedder = state["embedder"]
        if active_registry is None or active_store is None or active_embedder is None:
            return JSONResponse(
                status_code=503,
                content={"error": "backend_unavailable", "detail": "Storage not initialized."},
            )

        try:
            existing = active_registry.get_user_source_by_sha256(file_sha256)
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={"error": "backend_unavailable", "detail": str(exc)},
            )
        if existing is not None:
            return {
                "status": "duplicate",
                "source": {
                    "doc_id": str(existing["source_id"]),
                    "title": str(existing["title"]),
                    "filename": str(existing["filename"]),
                    "source_type": str(existing["source_type"]).upper(),
                    "kind": "upload",
                    "chunk_count": int(existing.get("chunk_count", 0)),
                    "page_count": int(existing.get("page_count", 1)),
                },
            }

        source_id = uuid4()
        resolved_title = (title or "").strip() or clean_source_title(filename)
        try:
            chunks, page_count, source_type = parse_uploaded_document(
                filename=filename,
                data=data,
                doc_id=source_id,
                file_sha256=file_sha256,
                title=resolved_title,
                prose_max_tokens=cfg.chunking.prose_max_tokens,
                prose_overlap_tokens=cfg.chunking.prose_overlap_tokens,
                table_max_tokens=cfg.chunking.table_max_tokens,
            )
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"error": "parse_failed", "detail": f"Could not parse file: {exc}"},
            )

        if not chunks:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "no_extractable_text",
                    "detail": "No readable text or tables were found in this document.",
                },
            )

        try:
            points = _universal_chunks_to_points(chunks, active_embedder)
            active_store.upsert_chunks(points)
            row = active_registry.upsert_user_source(
                source_id=source_id,
                title=resolved_title,
                filename=filename,
                source_type=source_type,
                file_sha256=file_sha256,
                page_count=page_count,
                chunk_count=len(chunks),
            )
        except Exception as exc:
            with suppress(Exception):
                active_store.delete_by_sha256(file_sha256)
            return JSONResponse(
                status_code=503,
                content={"error": "index_failed", "detail": str(exc)},
            )

        return {
            "status": "indexed",
            "source": {
                "doc_id": str(row["source_id"]),
                "title": str(row["title"]),
                "filename": str(row["filename"]),
                "source_type": str(row["source_type"]).upper(),
                "kind": "upload",
                "chunk_count": int(row["chunk_count"]),
                "page_count": int(row["page_count"]),
            },
        }

    @app.post("/api/sources/text")
    async def upload_text_source(req: PasteSourceRequest) -> Any:
        content = req.content.strip()
        title = req.title.strip()
        if not content or not title:
            return JSONResponse(
                status_code=422,
                content={"error": "invalid_input", "detail": "Title and content are required."},
            )

        data = content.encode("utf-8")
        file_sha256 = compute_bytes_sha256(data)
        active_registry = state["registry"]
        active_store = state["store"]
        active_embedder = state["embedder"]
        if active_registry is None or active_store is None or active_embedder is None:
            return JSONResponse(
                status_code=503,
                content={"error": "backend_unavailable", "detail": "Storage not initialized."},
            )

        existing = active_registry.get_user_source_by_sha256(file_sha256)
        if existing is not None:
            return {
                "status": "duplicate",
                "source": {
                    "doc_id": str(existing["source_id"]),
                    "title": str(existing["title"]),
                    "filename": str(existing["filename"]),
                    "source_type": str(existing["source_type"]).upper(),
                    "kind": "upload",
                    "chunk_count": int(existing.get("chunk_count", 0)),
                    "page_count": int(existing.get("page_count", 1)),
                },
            }

        source_id = uuid4()
        chunks, page_count = parse_pasted_text(
            title=title,
            content=content,
            doc_id=source_id,
            file_sha256=file_sha256,
            prose_max_tokens=cfg.chunking.prose_max_tokens,
            prose_overlap_tokens=cfg.chunking.prose_overlap_tokens,
            table_max_tokens=cfg.chunking.table_max_tokens,
        )
        if not chunks:
            return JSONResponse(
                status_code=400,
                content={"error": "no_extractable_text", "detail": "No readable text found."},
            )

        try:
            points = _universal_chunks_to_points(chunks, active_embedder)
            active_store.upsert_chunks(points)
            row = active_registry.upsert_user_source(
                source_id=source_id,
                title=title,
                filename=f"{title[:40]}.txt",
                source_type="text",
                file_sha256=file_sha256,
                page_count=page_count,
                chunk_count=len(chunks),
            )
        except Exception as exc:
            with suppress(Exception):
                active_store.delete_by_sha256(file_sha256)
            return JSONResponse(
                status_code=503,
                content={"error": "index_failed", "detail": str(exc)},
            )

        return {
            "status": "indexed",
            "source": {
                "doc_id": str(row["source_id"]),
                "title": str(row["title"]),
                "filename": str(row["filename"]),
                "source_type": str(row["source_type"]).upper(),
                "kind": "upload",
                "chunk_count": int(row["chunk_count"]),
                "page_count": int(row["page_count"]),
            },
        }

    @app.delete("/api/sources/{source_id}")
    def delete_source(source_id: str) -> Any:
        try:
            parsed_uuid = UUID(source_id)
        except ValueError:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_source_id", "detail": "Source ID must be a UUID."},
            )

        active_registry = state["registry"]
        active_store = state["store"]
        if active_registry is None or active_store is None:
            return JSONResponse(
                status_code=503,
                content={"error": "backend_unavailable", "detail": "Storage not initialized."},
            )
        file_sha = active_registry.delete_user_source(parsed_uuid)
        if file_sha is None:
            return JSONResponse(
                status_code=404,
                content={"error": "not_found", "detail": "User source not found."},
            )
        active_store.delete_by_sha256(file_sha)
        return {"deleted": True, "doc_id": source_id}

    @app.post("/api/feedback")
    async def submit_feedback(req: FeedbackRequest) -> Any:
        if not _is_key_configured(cfg.env.coarena_api_key):
            return JSONResponse(
                status_code=503,
                content={
                    "error": "coarena_api_key_missing",
                    "detail": "Set COARENA_API_KEY in .env to send reply ratings.",
                },
            )

        score = 1 if req.rating in {"up", 1} else -1
        payload: dict[str, Any] = {
            "id": req.response_id,
            "response_id": req.response_id,
            "rating": score,
        }
        if req.comment:
            payload["comment"] = req.comment
        headers = {
            "Authorization": f"Bearer {cfg.env.coarena_api_key}",
            "Content-Type": "application/json",
        }
        url = f"{coarena_base_url}/feedback"
        try:
            if feedback_client is not None:
                resp = await feedback_client.post(url, headers=headers, json=payload)
            else:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                return JSONResponse(
                    status_code=resp.status_code,
                    content={"error": "feedback_rejected", "detail": resp.text[:300]},
                )
            return {"ok": True, "rating": score}
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={"error": "feedback_unavailable", "detail": str(exc)},
            )

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest) -> Any:
        question = req.question.strip()
        if not question:
            return JSONResponse(
                status_code=422,
                content={"error": "empty_question", "detail": "Question must not be blank."},
            )

        ticker = _normalize_optional(req.ticker)
        sector = _normalize_optional(req.sector)
        section = _normalize_optional(req.section)
        doc_ids = [d.strip() for d in (req.doc_ids or []) if d and d.strip()] or None
        # Default web chat scope to user-uploaded universal documents unless explicitly overridden.
        if not any([doc_ids, ticker, req.fiscal_year, sector]):
            sector = "User-Upload"
        search_filter = SearchFilter(
            doc_ids=doc_ids,
            ticker=ticker.upper() if ticker else None,
            fiscal_year=req.fiscal_year,
            sector=sector,
            section=section,
        )

        provider, active_model = _resolve_provider(cfg)
        use_llm = state["injected_agent"] or provider in {"coarena", "groq"}
        if not use_llm:
            if req.require_llm:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": "api_key_missing",
                        "detail": (
                            "Set COARENA_API_KEY (recommended, 1M free context) or "
                            "GROQ_API_KEY in .env and restart `verirag serve`."
                        ),
                    },
                )

            tier_cfg = TIER_CONFIGS[req.tier]
            active_store = state["store"]
            active_embedder = state["embedder"]
            active_reranker = state["reranker"]
            if active_store is None or active_embedder is None or active_reranker is None:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": "backend_unavailable",
                        "detail": "Retrieval backend is not initialized.",
                    },
                )
            try:
                candidates, retrieval_latency_ms = active_store.retrieve(
                    question,
                    embedder=active_embedder,
                    mode=tier_cfg.retrieval_mode,
                    prefetch_limit=cfg.qdrant.prefetch_limit,
                    rrf_top_n=cfg.qdrant.rrf_top_n,
                    rrf_k=cfg.qdrant.rrf_k,
                    filters=search_filter,
                )
                rerank_result = await active_reranker.rerank(
                    question,
                    candidates,
                    top_k=cfg.qdrant.final_top_k,
                    enabled=tier_cfg.rerank_enabled,
                )
            except Exception as exc:
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": "backend_unavailable",
                        "detail": (
                            "Cannot query Qdrant. Start Docker services and run "
                            f"`verirag init-db` first. ({exc})"
                        ),
                    },
                )

            chunks: list[RetrievedChunk] = list(rerank_result.chunks)
            answer_text = _format_retrieval_only_answer(chunks)
            citations = list(dict.fromkeys(c.format_citation() for c in chunks))
            cited_doc_ids = list(dict.fromkeys(c.doc_id for c in chunks if c.doc_id))
            telemetry = QueryTelemetry(
                trace_id=str(uuid4()),
                tier=req.tier,
                retrieval_latency_ms=round(retrieval_latency_ms, 2),
                rerank_status=rerank_result.rerank_status,
                rerank_latency_ms=round(rerank_result.rerank_latency_ms, 2),
                rerank_fallback_used=rerank_result.rerank_fallback_used,
                tool_calls_count=0,
                llm_latency_ms=0.0,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                cited_doc_ids=cited_doc_ids,
            )
            append_telemetry(telemetry, cfg.telemetry.jsonl_path)
            return ChatResponse(
                answer=answer_text,
                mode="retrieval_only",
                provider="retrieval_only",
                model="",
                response_id=None,
                abstained=len(chunks) == 0,
                citations=citations,
                sources=[_chunk_to_source(idx, c) for idx, c in enumerate(chunks, start=1)],
                telemetry=telemetry,
            )

        active_agent = state["agent"]
        if active_agent is None:
            return JSONResponse(
                status_code=503,
                content={
                    "error": "backend_unavailable",
                    "detail": "VeriRAG agent is not initialized.",
                },
            )

        try:
            call_kwargs: dict[str, Any] = {
                "tier": req.tier,
                "filters": search_filter,
            }
            if req.model and not state["injected_agent"]:
                call_kwargs["model_override"] = req.model
            if not state["injected_agent"]:
                call_kwargs["abstention_message"] = UNIVERSAL_ABSTENTION_MESSAGE
                if provider == "coarena":
                    call_kwargs["top_k_override"] = 12
            resp = await active_agent.answer(question, **call_kwargs)
        except Exception as exc:
            return JSONResponse(
                status_code=503,
                content={"error": "backend_unavailable", "detail": str(exc)},
            )

        sources = [_chunk_to_source(idx, chunk) for idx, chunk in enumerate(resp.chunks, start=1)]
        return ChatResponse(
            answer=resp.answer,
            mode="llm",
            provider="injected" if state["injected_agent"] else provider,
            model=getattr(resp, "model", "") or active_model,
            response_id=getattr(resp, "response_id", None),
            abstained=is_abstention(resp.answer),
            citations=list(resp.citations),
            sources=sources,
            telemetry=resp.telemetry,
        )

    return app
