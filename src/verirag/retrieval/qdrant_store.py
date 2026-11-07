"""Qdrant hybrid collection manager and payload-indexed vector store."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models


@dataclass(frozen=True)
class ChunkPoint:
    """Point payload + dual vectors for Qdrant hybrid indexing."""

    chunk_id: str
    dense_vector: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]
    payload: dict[str, Any]


KEYWORD_INDEX_FIELDS: tuple[str, ...] = (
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
        self.client = client or QdrantClient(url=url, timeout=30.0)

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
