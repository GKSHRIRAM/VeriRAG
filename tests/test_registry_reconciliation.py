"""Integration tests for Postgres + Qdrant SHA-256 skip and atomic 10-K/A flip."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest

from verirag.config import load_config
from verirag.db.registry import ChunkRecord, DocumentRegistry
from verirag.retrieval.qdrant_store import ChunkPoint, QdrantHybridStore

TEST_TICKER = "TSTQ"
TEST_FY = 2025


def _dummy_dense(seed: float = 0.1, dim: int = 384) -> list[float]:
    return [seed] * dim


@pytest.fixture
def live_stores() -> Iterator[tuple[DocumentRegistry, QdrantHybridStore]]:
    cfg = load_config("config.yaml")
    registry = DocumentRegistry(cfg.env.postgres_dsn)
    store = QdrantHybridStore(
        url=cfg.env.qdrant_url,
        collection_name=cfg.qdrant.collection_name,
        dense_dim=cfg.qdrant.dense_dim,
    )

    try:
        registry.apply_schema()
        store.ensure_collection()
    except Exception as exc:
        pytest.fail(f"Docker Postgres/Qdrant must be running for integration tests: {exc}")

    # Ensure clean slate before and after test
    with psycopg.connect(cfg.env.postgres_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT file_sha256 FROM documents WHERE ticker = %s AND fiscal_year = %s",
            (TEST_TICKER, TEST_FY),
        )
        for (sha,) in cur.fetchall():
            store.delete_by_sha256(str(sha))
        cur.execute(
            "DELETE FROM documents WHERE ticker = %s AND fiscal_year = %s",
            (TEST_TICKER, TEST_FY),
        )
        conn.commit()

    yield registry, store

    with psycopg.connect(cfg.env.postgres_dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT file_sha256 FROM documents WHERE ticker = %s AND fiscal_year = %s",
            (TEST_TICKER, TEST_FY),
        )
        for (sha,) in cur.fetchall():
            store.delete_by_sha256(str(sha))
        cur.execute(
            "DELETE FROM documents WHERE ticker = %s AND fiscal_year = %s",
            (TEST_TICKER, TEST_FY),
        )
        conn.commit()


def test_init_db_is_idempotent(
    live_stores: tuple[DocumentRegistry, QdrantHybridStore],
) -> None:
    registry, store = live_stores
    registry.apply_schema()
    store.ensure_collection()
    assert store.client.collection_exists(store.collection_name)


def test_sha256_skip_and_atomic_amendment_flip(
    live_stores: tuple[DocumentRegistry, QdrantHybridStore],
) -> None:
    registry, store = live_stores

    sha_v1 = "a" * 64
    sha_v2 = "b" * 64

    # 1. Initial 10-K decision is index_new
    decision_v1 = registry.check_ingest_status(TEST_TICKER, TEST_FY, sha_v1)
    assert decision_v1.action == "index_new"

    doc_v1 = uuid4()
    chunk_v1 = uuid4()
    registry.register_pending(
        doc_id=doc_v1,
        ticker=TEST_TICKER,
        cik="0009999999",
        sector="Big-Tech",
        filing_type="10-K",
        fiscal_year=TEST_FY,
        file_sha256=sha_v1,
    )
    store.upsert_chunks(
        [
            ChunkPoint(
                chunk_id=str(chunk_v1),
                dense_vector=_dummy_dense(0.1),
                sparse_indices=[1, 5],
                sparse_values=[1.0, 0.5],
                payload={
                    "doc_id": str(doc_v1),
                    "chunk_id": str(chunk_v1),
                    "ticker": TEST_TICKER,
                    "cik": "0009999999",
                    "sector": "Big-Tech",
                    "filing_type": "10-K",
                    "fiscal_year": TEST_FY,
                    "section": "Item 8",
                    "page_num": 1,
                    "chunk_type": "table",
                    "unit_hint": "in millions",
                    "file_sha256": sha_v1,
                    "is_active": False,
                    "text": "Original revenue: 100",
                    "token_count": 5,
                },
            )
        ]
    )
    superseded = registry.activate_document(
        doc_id=doc_v1,
        ticker=TEST_TICKER,
        fiscal_year=TEST_FY,
        chunks=[
            ChunkRecord(
                chunk_id=chunk_v1,
                doc_id=doc_v1,
                section="Item 8",
                page_num=1,
                chunk_type="table",
                token_count=5,
            )
        ],
    )
    assert superseded == []
    store.set_active_by_sha256(sha_v1, True)

    assert store.count_by_filter(is_active=True, ticker=TEST_TICKER, fiscal_year=TEST_FY) == 1

    # 2. Re-checking unchanged SHA-256 must skip
    skip_decision = registry.check_ingest_status(TEST_TICKER, TEST_FY, sha_v1)
    assert skip_decision.action == "skipped_unchanged"
    assert skip_decision.doc_id == doc_v1

    # 3. Amended 10-K/A with new SHA-256 must atomically supersede v1
    amend_decision = registry.check_ingest_status(TEST_TICKER, TEST_FY, sha_v2)
    assert amend_decision.action == "amend_existing"
    assert amend_decision.existing_active_sha256 == sha_v1

    doc_v2 = uuid4()
    chunk_v2 = uuid4()
    registry.register_pending(
        doc_id=doc_v2,
        ticker=TEST_TICKER,
        cik="0009999999",
        sector="Big-Tech",
        filing_type="10-K/A",
        fiscal_year=TEST_FY,
        file_sha256=sha_v2,
    )
    store.upsert_chunks(
        [
            ChunkPoint(
                chunk_id=str(chunk_v2),
                dense_vector=_dummy_dense(0.2),
                sparse_indices=[1, 6],
                sparse_values=[1.0, 0.8],
                payload={
                    "doc_id": str(doc_v2),
                    "chunk_id": str(chunk_v2),
                    "ticker": TEST_TICKER,
                    "cik": "0009999999",
                    "sector": "Big-Tech",
                    "filing_type": "10-K/A",
                    "fiscal_year": TEST_FY,
                    "section": "Item 8",
                    "page_num": 1,
                    "chunk_type": "table",
                    "unit_hint": "in millions",
                    "file_sha256": sha_v2,
                    "is_active": False,
                    "text": "Amended revenue: 105",
                    "token_count": 5,
                },
            )
        ]
    )
    superseded = registry.activate_document(
        doc_id=doc_v2,
        ticker=TEST_TICKER,
        fiscal_year=TEST_FY,
        chunks=[
            ChunkRecord(
                chunk_id=chunk_v2,
                doc_id=doc_v2,
                section="Item 8",
                page_num=1,
                chunk_type="table",
                token_count=5,
            )
        ],
    )
    assert superseded == [sha_v1]
    store.set_active_by_sha256(sha_v2, True)
    for old_sha in superseded:
        store.set_active_by_sha256(old_sha, False)

    # Exactly 1 active row in Postgres and old row carries superseded_at
    with psycopg.connect(registry.dsn) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_id, filing_type, is_active, superseded_at
            FROM documents
            WHERE ticker = %s AND fiscal_year = %s
            ORDER BY filing_type
            """,
            (TEST_TICKER, TEST_FY),
        )
        rows = cur.fetchall()
    assert len(rows) == 2
    old_row, new_row = rows
    assert old_row[0] == doc_v1 and old_row[2] is False and old_row[3] is not None
    assert new_row[0] == doc_v2 and new_row[2] is True and new_row[3] is None

    # Exactly 1 active chunk in Qdrant and 0 active chunks for old sha
    assert store.count_by_filter(is_active=True, ticker=TEST_TICKER, fiscal_year=TEST_FY) == 1
    assert store.count_by_filter(is_active=True, file_sha256=sha_v1) == 0
    assert store.count_by_filter(is_active=False, file_sha256=sha_v1) == 1
    assert store.count_by_filter(is_active=True, file_sha256=sha_v2) == 1
