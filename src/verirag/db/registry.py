"""PostgreSQL document registry with SHA-256 gatekeeping and atomic 10-K/A reconciliation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

IngestAction = Literal["index_new", "amend_existing", "retry_incomplete", "skipped_unchanged"]


@dataclass(frozen=True)
class IngestDecision:
    action: IngestAction
    doc_id: UUID | None = None
    existing_active_sha256: str | None = None


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: UUID
    doc_id: UUID
    section: str
    page_num: int
    chunk_type: Literal["prose", "table"]
    token_count: int


def compute_file_sha256(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


class DocumentRegistry:
    """PostgreSQL-backed registry enforcing hash idempotency and single-active revisions."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.connect(self.dsn, row_factory=dict_row)

    def apply_schema(self) -> None:
        """Apply DDL from schema.sql idempotently."""
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(ddl)
            conn.commit()

    def check_ingest_status(
        self,
        ticker: str,
        fiscal_year: int,
        file_sha256: str,
    ) -> IngestDecision:
        """Decide whether to skip, retry, index, or amend a filing."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT doc_id, status, is_active
                FROM documents
                WHERE ticker = %s AND fiscal_year = %s AND file_sha256 = %s
                """,
                (ticker, fiscal_year, file_sha256),
            )
            exact = cur.fetchone()

            if exact is not None:
                if exact["status"] == "INDEXED" and exact["is_active"]:
                    return IngestDecision(
                        action="skipped_unchanged",
                        doc_id=exact["doc_id"],
                        existing_active_sha256=file_sha256,
                    )
                return IngestDecision(
                    action="retry_incomplete",
                    doc_id=exact["doc_id"],
                    existing_active_sha256=self._fetch_active_sha256(cur, ticker, fiscal_year),
                )

            active_sha = self._fetch_active_sha256(cur, ticker, fiscal_year)
            if active_sha is not None:
                return IngestDecision(
                    action="amend_existing",
                    existing_active_sha256=active_sha,
                )
            return IngestDecision(action="index_new")

    @staticmethod
    def _fetch_active_sha256(
        cur: psycopg.Cursor[dict[str, Any]],
        ticker: str,
        fiscal_year: int,
    ) -> str | None:
        cur.execute(
            """
            SELECT file_sha256
            FROM documents
            WHERE ticker = %s AND fiscal_year = %s AND is_active = TRUE
            """,
            (ticker, fiscal_year),
        )
        row = cur.fetchone()
        return str(row["file_sha256"]) if row is not None else None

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
        """Insert a new PENDING document row before parsing."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (
                    doc_id, ticker, cik, sector, filing_type,
                    fiscal_year, file_sha256, status, is_active, chunk_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'PENDING', FALSE, 0)
                RETURNING doc_id
                """,
                (doc_id, ticker, cik, sector, filing_type, fiscal_year, file_sha256),
            )
            row = cur.fetchone()
            conn.commit()
            assert row is not None
            return row["doc_id"]

    def activate_document(
        self,
        *,
        doc_id: UUID,
        ticker: str,
        fiscal_year: int,
        chunks: list[ChunkRecord],
    ) -> list[str]:
        """Atomically supersede any prior active filing and activate doc_id.

        Returns the list of superseded file_sha256 digests so Qdrant payloads
        can be flipped to is_active=False.
        """
        with self._connect() as conn, conn.cursor() as cur:
            # Partial unique index idx_documents_one_active is non-deferrable in Postgres,
            # so prior active revisions must be deactivated BEFORE activating the new row.
            cur.execute(
                """
                UPDATE documents
                SET is_active = FALSE,
                    superseded_at = NOW(),
                    updated_at = NOW()
                WHERE ticker = %s
                  AND fiscal_year = %s
                  AND is_active = TRUE
                  AND doc_id <> %s
                RETURNING file_sha256
                """,
                (ticker, fiscal_year, doc_id),
            )
            superseded_hashes = [str(row["file_sha256"]) for row in cur.fetchall()]

            cur.execute(
                "DELETE FROM document_chunks WHERE doc_id = %s",
                (doc_id,),
            )

            if chunks:
                cur.executemany(
                    """
                    INSERT INTO document_chunks (
                        chunk_id, doc_id, section, page_num, chunk_type, token_count
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            c.chunk_id,
                            c.doc_id,
                            c.section,
                            c.page_num,
                            c.chunk_type,
                            c.token_count,
                        )
                        for c in chunks
                    ],
                )

            cur.execute(
                """
                UPDATE documents
                SET status = 'INDEXED',
                    is_active = TRUE,
                    chunk_count = %s,
                    superseded_at = NULL,
                    updated_at = NOW()
                WHERE doc_id = %s
                """,
                (len(chunks), doc_id),
            )
            conn.commit()
            return superseded_hashes

    def reset_for_retry(self, doc_id: UUID, *, filing_type: str) -> UUID:
        """Reset an incomplete PENDING/FAILED document row so ingestion can retry cleanly."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM document_chunks WHERE doc_id = %s", (doc_id,))
            cur.execute(
                """
                UPDATE documents
                SET filing_type = %s,
                    status = 'PENDING',
                    is_active = FALSE,
                    chunk_count = 0,
                    superseded_at = NULL,
                    updated_at = NOW()
                WHERE doc_id = %s
                RETURNING doc_id
                """,
                (filing_type, doc_id),
            )
            row = cur.fetchone()
            conn.commit()
            assert row is not None
            return row["doc_id"]

    def mark_failed(self, doc_id: UUID) -> None:
        """Mark an incomplete document ingestion attempt as FAILED."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents
                SET status = 'FAILED',
                    is_active = FALSE,
                    updated_at = NOW()
                WHERE doc_id = %s
                """,
                (doc_id,),
            )
            conn.commit()

    def get_active_documents(self) -> list[dict[str, Any]]:
        """Return all currently active indexed documents ordered by ticker and fiscal_year."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT doc_id, ticker, cik, sector, filing_type, fiscal_year,
                       file_sha256, status, is_active, chunk_count,
                       created_at, updated_at, superseded_at
                FROM documents
                WHERE is_active = TRUE
                ORDER BY ticker, fiscal_year
                """
            )
            return list(cur.fetchall())

    def get_user_source_by_sha256(self, file_sha256: str) -> dict[str, Any] | None:
        """Return existing user-uploaded source row for a given SHA-256 hash, if any."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_id, title, filename, source_type, file_sha256,
                       page_count, chunk_count, is_active, created_at
                FROM user_sources
                WHERE file_sha256 = %s
                """,
                (file_sha256,),
            )
            row = cur.fetchone()
            return dict(row) if row is not None else None

    def upsert_user_source(
        self,
        *,
        source_id: UUID,
        title: str,
        filename: str,
        source_type: str,
        file_sha256: str,
        page_count: int,
        chunk_count: int,
    ) -> dict[str, Any]:
        """Insert or update a user-uploaded source row in PostgreSQL."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO user_sources (
                    source_id, title, filename, source_type, file_sha256,
                    page_count, chunk_count, is_active
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, TRUE)
                ON CONFLICT (file_sha256) DO UPDATE
                SET title = EXCLUDED.title,
                    filename = EXCLUDED.filename,
                    page_count = EXCLUDED.page_count,
                    chunk_count = EXCLUDED.chunk_count,
                    is_active = TRUE
                RETURNING source_id, title, filename, source_type, file_sha256,
                          page_count, chunk_count, is_active, created_at
                """,
                (
                    source_id,
                    title,
                    filename,
                    source_type,
                    file_sha256,
                    page_count,
                    chunk_count,
                ),
            )
            row = cur.fetchone()
            conn.commit()
            assert row is not None
            return dict(row)

    def list_user_sources(self) -> list[dict[str, Any]]:
        """List all active user-uploaded NotebookLM sources newest first."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_id, title, filename, source_type, file_sha256,
                       page_count, chunk_count, is_active, created_at
                FROM user_sources
                WHERE is_active = TRUE
                ORDER BY created_at DESC
                """
            )
            return list(cur.fetchall())

    def delete_user_source(self, source_id: UUID) -> str | None:
        """Delete a user-uploaded source and return its file_sha256 for Qdrant cleanup."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM user_sources WHERE source_id = %s RETURNING file_sha256",
                (source_id,),
            )
            row = cur.fetchone()
            conn.commit()
            return str(row["file_sha256"]) if row is not None else None
