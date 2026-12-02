"""FastEmbed dense + BM25 hybrid indexer with hash-before-parse short-circuiting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from verirag.config import VeriRAGConfig
from verirag.db.registry import ChunkRecord, DocumentRegistry, compute_file_sha256
from verirag.ingest.docling_parser import (
    DoclingFilingParser,
    ParsedChunk,
    parse_filing_metadata,
)
from verirag.retrieval.qdrant_store import ChunkPoint, QdrantHybridStore

IngestResultStatus = Literal["indexed", "amended", "skipped_unchanged", "failed"]


@dataclass(frozen=True)
class IngestOutcome:
    """Outcome summary for a single PDF ingestion attempt."""

    pdf_path: Path
    status: IngestResultStatus
    file_sha256: str
    doc_id: UUID | None = None
    chunk_count: int = 0
    error: str | None = None


class HybridEmbedder:
    """Local zero-API-cost FastEmbed generator for dense (bge-small) and BM25 sparse vectors."""

    def __init__(
        self,
        dense_model: str = "BAAI/bge-small-en-v1.5",
        sparse_model: str = "Qdrant/bm25",
    ) -> None:
        self.dense_model_name = dense_model
        self.sparse_model_name = sparse_model
        self._dense: Any | None = None
        self._sparse: Any | None = None

    def _get_dense(self) -> Any:
        if self._dense is None:
            from fastembed import TextEmbedding

            self._dense = TextEmbedding(model_name=self.dense_model_name)
        return self._dense

    def _get_sparse(self) -> Any:
        if self._sparse is None:
            from fastembed import SparseTextEmbedding

            self._sparse = SparseTextEmbedding(model_name=self.sparse_model_name)
        return self._sparse

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._get_dense().embed(texts)]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        if not texts:
            return []
        results: list[tuple[list[int], list[float]]] = []
        for sparse_vec in self._get_sparse().embed(texts):
            indices = [int(i) for i in sparse_vec.indices.tolist()]
            values = [float(v) for v in sparse_vec.values.tolist()]
            results.append((indices, values))
        return results


class FilingIndexer:
    """Orchestrates SHA-256 gatekeeping, Docling parsing, embedding, and atomic upsert."""

    def __init__(
        self,
        *,
        cfg: VeriRAGConfig,
        registry: DocumentRegistry,
        store: QdrantHybridStore,
        parser: DoclingFilingParser | None = None,
        embedder: HybridEmbedder | None = None,
    ) -> None:
        self.cfg = cfg
        self.registry = registry
        self.store = store
        self.parser = parser or DoclingFilingParser(
            backend=cfg.chunking.parser_backend,
            prose_max_tokens=cfg.chunking.prose_max_tokens,
            prose_overlap_tokens=cfg.chunking.prose_overlap_tokens,
            table_max_tokens=cfg.chunking.table_max_tokens,
        )
        self.embedder = embedder or HybridEmbedder(
            dense_model=cfg.qdrant.dense_model,
            sparse_model=cfg.qdrant.sparse_model,
        )

    def _chunks_to_points(self, chunks: list[ParsedChunk]) -> list[ChunkPoint]:
        texts = [c.text for c in chunks]
        dense_vectors = self.embedder.embed_dense(texts)
        sparse_vectors = self.embedder.embed_sparse(texts)
        points: list[ChunkPoint] = []
        for chunk, dense, (indices, values) in zip(
            chunks, dense_vectors, sparse_vectors, strict=True
        ):
            payload = chunk.model_dump(mode="json")
            payload["is_active"] = False
            points.append(
                ChunkPoint(
                    chunk_id=str(chunk.chunk_id),
                    dense_vector=dense,
                    sparse_indices=indices,
                    sparse_values=values,
                    payload=payload,
                )
            )
        return points

    def ingest_file(
        self,
        pdf_path: Path,
        *,
        manifest_path: Path | None = None,
    ) -> IngestOutcome:
        """Ingest a single PDF filing strictly checking SHA-256 before invoking Docling."""
        file_sha256 = compute_file_sha256(pdf_path)
        metadata = parse_filing_metadata(pdf_path, self.cfg, manifest_path=manifest_path)

        # Hash-before-parse gatekeeper: never call Docling on an unchanged indexed filing
        decision = self.registry.check_ingest_status(
            ticker=metadata.ticker,
            fiscal_year=metadata.fiscal_year,
            file_sha256=file_sha256,
        )
        if decision.action == "skipped_unchanged":
            return IngestOutcome(
                pdf_path=pdf_path,
                status="skipped_unchanged",
                file_sha256=file_sha256,
                doc_id=decision.doc_id,
            )

        if decision.action == "retry_incomplete" and decision.doc_id is not None:
            doc_id = self.registry.reset_for_retry(
                decision.doc_id,
                filing_type=metadata.filing_type,
            )
            self.store.delete_by_sha256(file_sha256)
        else:
            doc_id = uuid4()
            self.registry.register_pending(
                doc_id=doc_id,
                ticker=metadata.ticker,
                cik=metadata.cik,
                sector=metadata.sector,
                filing_type=metadata.filing_type,
                fiscal_year=metadata.fiscal_year,
                file_sha256=file_sha256,
            )

        upserted = False
        try:
            chunks = self.parser.parse_pdf(
                pdf_path,
                doc_id=doc_id,
                metadata=metadata,
                file_sha256=file_sha256,
            )
            points = self._chunks_to_points(chunks)
            self.store.upsert_chunks(points)
            upserted = True

            records = [
                ChunkRecord(
                    chunk_id=c.chunk_id,
                    doc_id=doc_id,
                    section=c.section,
                    page_num=c.page_num,
                    chunk_type=c.chunk_type,
                    token_count=c.token_count,
                )
                for c in chunks
            ]
            superseded_hashes = self.registry.activate_document(
                doc_id=doc_id,
                ticker=metadata.ticker,
                fiscal_year=metadata.fiscal_year,
                chunks=records,
            )
            self.store.set_active_by_sha256(file_sha256, True)
            for old_sha in superseded_hashes:
                self.store.set_active_by_sha256(old_sha, False)
        except Exception as exc:
            if upserted:
                self.store.delete_by_sha256(file_sha256)
            self.registry.mark_failed(doc_id)
            return IngestOutcome(
                pdf_path=pdf_path,
                status="failed",
                file_sha256=file_sha256,
                doc_id=doc_id,
                error=str(exc),
            )

        result_status: IngestResultStatus = (
            "amended"
            if decision.action == "amend_existing"
            or (
                decision.action == "retry_incomplete"
                and decision.existing_active_sha256 is not None
                and decision.existing_active_sha256 != file_sha256
            )
            else "indexed"
        )
        return IngestOutcome(
            pdf_path=pdf_path,
            status=result_status,
            file_sha256=file_sha256,
            doc_id=doc_id,
            chunk_count=len(chunks),
        )

    def ingest_directory(self, directory: Path) -> list[IngestOutcome]:
        """Ingest all PDF filings in sorted order (10-K before 10-K-A)."""
        manifest_path = directory / "manifest.yaml"
        pdfs = sorted(
            directory.glob("*.pdf"),
            key=lambda p: (1 if "10-K-A" in p.name else 0, p.name),
        )
        outcomes: list[IngestOutcome] = []
        for pdf in pdfs:
            outcomes.append(self.ingest_file(pdf, manifest_path=manifest_path))
        return outcomes
