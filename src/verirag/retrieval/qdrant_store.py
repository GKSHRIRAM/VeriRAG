"""Qdrant hybrid collection manager and payload-indexed vector store."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel
from qdrant_client import QdrantClient, models


class RetrievedChunk(BaseModel):
    """Retrieved passage with provenance metadata and similarity/fusion score."""

    chunk_id: str
    doc_id: str
    ticker: str
    cik: str = ""
    sector: str = ""
    filing_type: str = "10-K"
    fiscal_year: int
    section: str
    page_num: int
    chunk_type: str = "prose"
    unit_hint: str | None = None
    source_title: str | None = None
    file_sha256: str = ""
    text: str
    score: float = 0.0

    def format_citation(self) -> str:
        """Render the canonical citation tag for SEC filings or universal uploads."""
        if self.sector == "User-Upload" or self.fiscal_year == 0:
            label = self.source_title or self.ticker or "Source"
            return f"[{label} | {self.section} | p.{self.page_num}]"
        return f"[{self.ticker} | FY{self.fiscal_year} | {self.section} | p.{self.page_num}]"


class SearchFilter(BaseModel):
    """Optional query-time metadata filters (is_active=True is always enforced)."""

    doc_ids: list[str] | None = None
    ticker: str | None = None
    tickers: list[str] | None = None
    sector: str | None = None
    fiscal_year: int | None = None
    fiscal_years: list[int] | None = None
    section: str | None = None


@dataclass(frozen=True)
class ChunkPoint:
    """Point payload + dual vectors for Qdrant hybrid indexing."""

    chunk_id: str
    dense_vector: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]
    payload: dict[str, Any]


KEYWORD_INDEX_FIELDS: tuple[str, ...] = (
    "doc_id",
    "ticker",
    "sector",
    "filing_type",
    "section",
    "file_sha256",
    "chunk_type",
)

INTEGER_INDEX_FIELDS: tuple[str, ...] = (
    "fiscal_year",
    "page_num",
)

BOOL_INDEX_FIELDS: tuple[str, ...] = ("is_active",)


class QdrantHybridStore:
    """Manages the unified verirag_filings collection with dense + BM25 vectors."""

    def __init__(
        self,
        url: str,
        collection_name: str = "verirag_filings",
        dense_dim: int = 384,
        client: QdrantClient | None = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.dense_dim = dense_dim
        self.client = client or QdrantClient(url=url, timeout=30.0, check_compatibility=False)

    def ensure_collection(self) -> None:
        """Create the hybrid collection and all mandatory payload indexes idempotently."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "bm25": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

        for field_name in KEYWORD_INDEX_FIELDS:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )

        for field_name in INTEGER_INDEX_FIELDS:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.INTEGER,
                wait=True,
            )

        for field_name in BOOL_INDEX_FIELDS:
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.BOOL,
                wait=True,
            )

    def upsert_chunks(self, points: Sequence[ChunkPoint], batch_size: int = 64) -> int:
        """Upsert chunk points with named dense and bm25 sparse vectors."""
        if not points:
            return 0

        qdrant_points = [
            models.PointStruct(
                id=pt.chunk_id,
                vector={
                    "dense": pt.dense_vector,
                    "bm25": models.SparseVector(
                        indices=pt.sparse_indices,
                        values=pt.sparse_values,
                    ),
                },
                payload=pt.payload,
            )
            for pt in points
        ]

        for start in range(0, len(qdrant_points), batch_size):
            batch = qdrant_points[start : start + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
                wait=True,
            )
        return len(qdrant_points)

    def set_active_by_sha256(self, file_sha256: str, is_active: bool) -> None:
        """Flip is_active payload flag for all points matching a filing SHA-256."""
        self.client.set_payload(
            collection_name=self.collection_name,
            payload={"is_active": is_active},
            points=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="file_sha256",
                            match=models.MatchValue(value=file_sha256),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def delete_by_sha256(self, file_sha256: str) -> None:
        """Remove all points belonging to a given filing SHA-256."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="file_sha256",
                            match=models.MatchValue(value=file_sha256),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def count_by_filter(
        self,
        *,
        is_active: bool | None = None,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        file_sha256: str | None = None,
    ) -> int:
        """Return exact point count matching the given payload conditions."""
        conditions: list[models.Condition] = []
        if is_active is not None:
            conditions.append(
                models.FieldCondition(key="is_active", match=models.MatchValue(value=is_active))
            )
        if ticker is not None:
            conditions.append(
                models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker))
            )
        if fiscal_year is not None:
            conditions.append(
                models.FieldCondition(
                    key="fiscal_year",
                    match=models.MatchValue(value=fiscal_year),
                )
            )
        if file_sha256 is not None:
            conditions.append(
                models.FieldCondition(
                    key="file_sha256",
                    match=models.MatchValue(value=file_sha256),
                )
            )
        flt = models.Filter(must=conditions) if conditions else None
        result = self.client.count(
            collection_name=self.collection_name,
            count_filter=flt,
            exact=True,
        )
        return int(result.count)

    @staticmethod
    def _build_filter(filters: SearchFilter | None = None) -> models.Filter:
        """Build a Qdrant filter that unconditionally enforces is_active = true."""
        must: list[models.Condition] = [
            models.FieldCondition(key="is_active", match=models.MatchValue(value=True))
        ]
        if filters is not None:
            if filters.doc_ids:
                must.append(
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchAny(any=list(filters.doc_ids)),
                    )
                )
            if filters.ticker:
                must.append(
                    models.FieldCondition(
                        key="ticker",
                        match=models.MatchValue(value=filters.ticker.upper()),
                    )
                )
            elif filters.tickers:
                must.append(
                    models.FieldCondition(
                        key="ticker",
                        match=models.MatchAny(any=[t.upper() for t in filters.tickers]),
                    )
                )
            if filters.sector:
                must.append(
                    models.FieldCondition(
                        key="sector",
                        match=models.MatchValue(value=filters.sector),
                    )
                )
            if filters.fiscal_year is not None:
                must.append(
                    models.FieldCondition(
                        key="fiscal_year",
                        match=models.MatchValue(value=filters.fiscal_year),
                    )
                )
            elif filters.fiscal_years:
                must.append(
                    models.FieldCondition(
                        key="fiscal_year",
                        match=models.MatchAny(any=list(filters.fiscal_years)),
                    )
                )
            if filters.section:
                must.append(
                    models.FieldCondition(
                        key="section",
                        match=models.MatchValue(value=filters.section),
                    )
                )
        return models.Filter(must=must)

    @staticmethod
    def _to_retrieved_chunk(point: Any) -> RetrievedChunk:
        payload = dict(point.payload or {})
        return RetrievedChunk(
            chunk_id=str(payload.get("chunk_id", point.id)),
            doc_id=str(payload.get("doc_id", "")),
            ticker=str(payload.get("ticker", "")),
            cik=str(payload.get("cik", "")),
            sector=str(payload.get("sector", "")),
            filing_type=str(payload.get("filing_type", "10-K")),
            fiscal_year=int(payload.get("fiscal_year", 0)),
            section=str(payload.get("section", "Overview")),
            page_num=int(payload.get("page_num", 1)),
            chunk_type=str(payload.get("chunk_type", "prose")),
            unit_hint=payload.get("unit_hint"),
            source_title=payload.get("source_title"),
            file_sha256=str(payload.get("file_sha256", "")),
            text=str(payload.get("text", "")),
            score=float(getattr(point, "score", 0.0) or 0.0),
        )

    def search_dense(
        self,
        dense_vector: list[float],
        *,
        limit: int = 20,
        filters: SearchFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Execute active-filtered dense-only vector search (Tiers 1 & 2 baseline)."""
        qdrant_filter = self._build_filter(filters)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vector,
            using="dense",
            query_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )
        return [self._to_retrieved_chunk(pt) for pt in response.points]

    def search_hybrid_rrf(
        self,
        dense_vector: list[float],
        sparse_indices: list[int],
        sparse_values: list[float],
        *,
        prefetch_limit: int = 30,
        rrf_top_n: int = 20,
        rrf_k: int = 60,
        filters: SearchFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Execute active-filtered native Qdrant Prefetch + RRF (k=60) hybrid search."""
        qdrant_filter = self._build_filter(filters)
        sparse_query = models.SparseVector(indices=sparse_indices, values=sparse_values)
        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vector,
                    using="dense",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using="bm25",
                    filter=qdrant_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=rrf_k)),
            limit=rrf_top_n,
            with_payload=True,
        )
        return [self._to_retrieved_chunk(pt) for pt in response.points]

    def retrieve(
        self,
        query: str,
        *,
        embedder: Any,
        mode: Literal["dense", "hybrid"] = "hybrid",
        prefetch_limit: int = 30,
        rrf_top_n: int = 20,
        rrf_k: int = 60,
        filters: SearchFilter | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        """Embed query and retrieve chunks in dense or hybrid mode, returning latency_ms."""
        started = time.perf_counter()
        dense_vec = embedder.embed_dense([query])[0]
        if mode == "dense":
            chunks = self.search_dense(dense_vec, limit=rrf_top_n, filters=filters)
        else:
            sparse_indices, sparse_values = embedder.embed_sparse([query])[0]
            chunks = self.search_hybrid_rrf(
                dense_vec,
                sparse_indices,
                sparse_values,
                prefetch_limit=prefetch_limit,
                rrf_top_n=rrf_top_n,
                rrf_k=rrf_k,
                filters=filters,
            )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return chunks, elapsed_ms
