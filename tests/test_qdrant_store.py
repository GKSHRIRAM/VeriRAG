"""Unit and live Docker integration tests for Qdrant dense and hybrid RRF retrieval."""

from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import pytest

from verirag.config import load_config
from verirag.retrieval.qdrant_store import ChunkPoint, QdrantHybridStore, SearchFilter

TEST_SHA_ACTIVE = "c" * 64
TEST_SHA_STALE = "d" * 64


def _unit_vec(index: int, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def test_build_filter_always_enforces_is_active() -> None:
    base_filter = QdrantHybridStore._build_filter(None)
    assert base_filter.must is not None
    keys = [c.key for c in base_filter.must]
    assert "is_active" in keys
    active_cond = next(c for c in base_filter.must if c.key == "is_active")
    assert active_cond.match.value is True  # type: ignore[union-attr]

    meta_filter = QdrantHybridStore._build_filter(
        SearchFilter(ticker="nvda", sector="Big-Tech", fiscal_year=2025, section="Item 8")
    )
    assert meta_filter.must is not None
    meta_keys = {c.key for c in meta_filter.must}
    assert meta_keys == {"is_active", "ticker", "sector", "fiscal_year", "section"}


@pytest.fixture
def seeded_qdrant() -> Iterator[tuple[QdrantHybridStore, str, str]]:
    cfg = load_config("config.yaml")
    store = QdrantHybridStore(
        url=cfg.env.qdrant_url,
        collection_name=cfg.qdrant.collection_name,
        dense_dim=cfg.qdrant.dense_dim,
    )
    store.ensure_collection()
    store.delete_by_sha256(TEST_SHA_ACTIVE)
    store.delete_by_sha256(TEST_SHA_STALE)

    active_id = str(uuid4())
    stale_id = str(uuid4())
    store.upsert_chunks(
        [
            ChunkPoint(
                chunk_id=active_id,
                dense_vector=_unit_vec(0),
                sparse_indices=[101, 202],
                sparse_values=[1.2, 0.8],
                payload={
                    "doc_id": str(uuid4()),
                    "chunk_id": active_id,
                    "ticker": "NVDT",
                    "cik": "0001045810",
                    "sector": "Big-Tech",
                    "filing_type": "10-K/A",
                    "fiscal_year": 2025,
                    "section": "Item 8",
                    "page_num": 52,
                    "chunk_type": "table",
                    "unit_hint": "in millions",
                    "file_sha256": TEST_SHA_ACTIVE,
                    "is_active": True,
                    "text": "Active amended NVDT revenue table 130,497",
                    "token_count": 10,
                },
            ),
            ChunkPoint(
                chunk_id=stale_id,
                dense_vector=_unit_vec(0),
                sparse_indices=[101, 202],
                sparse_values=[2.0, 2.0],
                payload={
                    "doc_id": str(uuid4()),
                    "chunk_id": stale_id,
                    "ticker": "NVDT",
                    "cik": "0001045810",
                    "sector": "Big-Tech",
                    "filing_type": "10-K",
                    "fiscal_year": 2025,
                    "section": "Item 8",
                    "page_num": 52,
                    "chunk_type": "table",
                    "unit_hint": "in millions",
                    "file_sha256": TEST_SHA_STALE,
                    "is_active": False,
                    "text": "Stale superseded NVDT revenue table 120,000",
                    "token_count": 10,
                },
            ),
        ]
    )

    yield store, active_id, stale_id

    store.delete_by_sha256(TEST_SHA_ACTIVE)
    store.delete_by_sha256(TEST_SHA_STALE)


def test_dense_and_hybrid_rrf_exclude_inactive_chunks(
    seeded_qdrant: tuple[QdrantHybridStore, str, str],
) -> None:
    store, active_id, stale_id = seeded_qdrant
    flt = SearchFilter(ticker="NVDT", fiscal_year=2025)

    dense_hits = store.search_dense(_unit_vec(0), limit=10, filters=flt)
    assert [h.chunk_id for h in dense_hits] == [active_id]
    assert stale_id not in [h.chunk_id for h in dense_hits]
    assert dense_hits[0].format_citation() == "[NVDT | FY2025 | Item 8 | p.52]"

    hybrid_hits = store.search_hybrid_rrf(
        _unit_vec(0),
        sparse_indices=[101, 202],
        sparse_values=[1.5, 1.0],
        prefetch_limit=10,
        rrf_top_n=10,
        rrf_k=60,
        filters=flt,
    )
    assert [h.chunk_id for h in hybrid_hits] == [active_id]
    assert stale_id not in [h.chunk_id for h in hybrid_hits]
