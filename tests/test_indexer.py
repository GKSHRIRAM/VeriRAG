"""Unit tests for FilingIndexer hash-before-parse guard, retries, and amendment flips."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from verirag.config import load_config
from verirag.db.registry import ChunkRecord, IngestDecision
from verirag.ingest.docling_parser import FilingMetadata, ParsedChunk
from verirag.ingest.indexer import FilingIndexer


class _FakeRegistry:
    def __init__(self) -> None:
        self.docs: dict[tuple[str, int, str], dict[str, Any]] = {}
        self.failed_ids: list[UUID] = []
        self.retried_ids: list[UUID] = []

    def check_ingest_status(
        self,
        ticker: str,
        fiscal_year: int,
        file_sha256: str,
    ) -> IngestDecision:
        key = (ticker, fiscal_year, file_sha256)
        active = next(
            (
                sha
                for (t, fy, sha), d in self.docs.items()
                if t == ticker and fy == fiscal_year and d["is_active"]
            ),
            None,
        )
        if key in self.docs:
            doc = self.docs[key]
            if doc["status"] == "INDEXED" and doc["is_active"]:
                return IngestDecision(
                    action="skipped_unchanged",
                    doc_id=doc["doc_id"],
                    existing_active_sha256=file_sha256,
                )
            return IngestDecision(
                action="retry_incomplete",
                doc_id=doc["doc_id"],
                existing_active_sha256=active,
            )
        if active is not None:
            return IngestDecision(action="amend_existing", existing_active_sha256=active)
        return IngestDecision(action="index_new")

    def register_pending(
        self,
        *,
        doc_id: UUID,
        ticker: str,
        cik: str,
        sector: str,
        filing_type: str,
        fiscal_year: int,
        file_sha256: str,
    ) -> UUID:
        self.docs[(ticker, fiscal_year, file_sha256)] = {
            "doc_id": doc_id,
            "ticker": ticker,
            "cik": cik,
            "sector": sector,
            "filing_type": filing_type,
            "fiscal_year": fiscal_year,
            "file_sha256": file_sha256,
            "status": "PENDING",
            "is_active": False,
        }
        return doc_id

    def reset_for_retry(self, doc_id: UUID, *, filing_type: str) -> UUID:
        self.retried_ids.append(doc_id)
        for doc in self.docs.values():
            if doc["doc_id"] == doc_id:
                doc["filing_type"] = filing_type
                doc["status"] = "PENDING"
                doc["is_active"] = False
        return doc_id

    def activate_document(
        self,
        *,
        doc_id: UUID,
        ticker: str,
        fiscal_year: int,
        chunks: list[ChunkRecord],
    ) -> list[str]:
        superseded: list[str] = []
        for (t, fy, sha), doc in self.docs.items():
            if t == ticker and fy == fiscal_year and doc["is_active"] and doc["doc_id"] != doc_id:
                doc["is_active"] = False
                superseded.append(sha)
        for doc in self.docs.values():
            if doc["doc_id"] == doc_id:
                doc["status"] = "INDEXED"
                doc["is_active"] = True
                doc["chunk_count"] = len(chunks)
        return superseded

    def mark_failed(self, doc_id: UUID) -> None:
        self.failed_ids.append(doc_id)
        for doc in self.docs.values():
            if doc["doc_id"] == doc_id:
                doc["status"] = "FAILED"
                doc["is_active"] = False


class _FakeStore:
    def __init__(self, *, fail_upsert: bool = False) -> None:
        self.points: dict[str, dict[str, Any]] = {}
        self.deleted_hashes: list[str] = []
        self.fail_upsert = fail_upsert

    def upsert_chunks(self, points: list[Any]) -> int:
        if self.fail_upsert:
            raise RuntimeError("Qdrant write failed")
        for pt in points:
            self.points[pt.chunk_id] = dict(pt.payload)
        return len(points)

    def set_active_by_sha256(self, file_sha256: str, is_active: bool) -> None:
        for payload in self.points.values():
            if payload["file_sha256"] == file_sha256:
                payload["is_active"] = is_active

    def delete_by_sha256(self, file_sha256: str) -> None:
        self.deleted_hashes.append(file_sha256)
        self.points = {
            cid: p for cid, p in self.points.items() if p["file_sha256"] != file_sha256
        }


class _CountingParser:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.call_count = 0
        self.fail_once = fail_once

    def parse_pdf(
        self,
        _pdf_path: Path,
        *,
        doc_id: UUID,
        metadata: FilingMetadata,
        file_sha256: str,
    ) -> list[ParsedChunk]:
        self.call_count += 1
        if self.fail_once and self.call_count == 1:
            raise RuntimeError("Docling parse crash")
        return [
            ParsedChunk(
                doc_id=doc_id,
                chunk_id=uuid4(),
                ticker=metadata.ticker,
                cik=metadata.cik,
                sector=metadata.sector,
                filing_type=metadata.filing_type,
                fiscal_year=metadata.fiscal_year,
                section="Item 8",
                page_num=1,
                chunk_type="table",
                unit_hint="in millions",
                file_sha256=file_sha256,
                is_active=False,
                text="*(in millions)*\n\n| Item | Val |\n| --- | --- |\n| Rev | 100 |",
                token_count=16,
            )
        ]


class _StubEmbedder:
    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [([1, 2], [0.9, 0.4]) for _ in texts]


def test_hash_before_parse_skips_docling_for_unchanged_pdf(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    pdf = tmp_path / "NVDA_2025_10-K.pdf"
    pdf.write_bytes(b"%PDF-1.4 unchanged filing bytes")

    registry = _FakeRegistry()
    store = _FakeStore()
    parser = _CountingParser()
    indexer = FilingIndexer(
        cfg=cfg,
        registry=registry,  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        parser=parser,  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )

    first = indexer.ingest_file(pdf)
    assert first.status == "indexed"
    assert first.chunk_count == 1
    assert parser.call_count == 1

    second = indexer.ingest_file(pdf)
    assert second.status == "skipped_unchanged"
    # Critical invariant: Docling must NOT be invoked on unchanged SHA-256
    assert parser.call_count == 1


def test_retry_recovers_from_failed_ingestion_and_cleans_orphans(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    pdf = tmp_path / "MSFT_2025_10-K.pdf"
    pdf.write_bytes(b"%PDF-1.4 retry test bytes")

    registry = _FakeRegistry()
    store = _FakeStore()
    parser = _CountingParser(fail_once=True)
    indexer = FilingIndexer(
        cfg=cfg,
        registry=registry,  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        parser=parser,  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )

    first = indexer.ingest_file(pdf)
    assert first.status == "failed"
    assert first.doc_id in registry.failed_ids

    second = indexer.ingest_file(pdf)
    assert second.status == "indexed"
    assert first.doc_id in registry.retried_ids
    assert second.file_sha256 in store.deleted_hashes
    assert len(store.points) == 1
    assert next(iter(store.points.values()))["is_active"] is True


def test_amendment_deactivates_old_chunks_and_activates_new(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    pdf_v1 = tmp_path / "GOOGL_2025_10-K.pdf"
    pdf_v2 = tmp_path / "GOOGL_2025_10-K-A.pdf"
    pdf_v1.write_bytes(b"%PDF-1.4 original filing")
    pdf_v2.write_bytes(b"%PDF-1.4 amended filing")

    registry = _FakeRegistry()
    store = _FakeStore()
    parser = _CountingParser()
    indexer = FilingIndexer(
        cfg=cfg,
        registry=registry,  # type: ignore[arg-type]
        store=store,  # type: ignore[arg-type]
        parser=parser,  # type: ignore[arg-type]
        embedder=_StubEmbedder(),  # type: ignore[arg-type]
    )

    out1 = indexer.ingest_file(pdf_v1)
    out2 = indexer.ingest_file(pdf_v2)

    assert out1.status == "indexed"
    assert out2.status == "amended"
    active_points = [p for p in store.points.values() if p["is_active"]]
    inactive_points = [p for p in store.points.values() if not p["is_active"]]
    assert len(active_points) == 1
    assert active_points[0]["file_sha256"] == out2.file_sha256
    assert len(inactive_points) == 1
    assert inactive_points[0]["file_sha256"] == out1.file_sha256
