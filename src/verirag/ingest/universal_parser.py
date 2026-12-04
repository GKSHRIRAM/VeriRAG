"""Universal NotebookLM-style document parser for PDF, DOCX, Markdown, TXT, CSV, and text."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

from verirag.ingest.docling_parser import (
    _MULTI_SPACE_SPLIT_RE,
    _table_rows_to_markdown,
    chunk_markdown_table,
    chunk_prose,
    count_tokens,
    detect_unit_hint,
    normalize_sec_section,
)

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".md", ".txt", ".csv")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")


@dataclass(frozen=True)
class UniversalChunk:
    """Qdrant-ready chunk produced from any user-uploaded document or pasted note."""

    doc_id: UUID
    chunk_id: UUID
    source_title: str
    source_type: str
    section: str
    page_num: int
    chunk_type: Literal["prose", "table"]
    unit_hint: str | None
    file_sha256: str
    text: str
    token_count: int

    def to_payload(self) -> dict[str, Any]:
        safe_ticker = re.sub(r"[^A-Za-z0-9]", "", self.source_title).upper()[:10] or "DOC"
        return {
            "doc_id": str(self.doc_id),
            "chunk_id": str(self.chunk_id),
            "ticker": safe_ticker,
            "cik": "",
            "sector": "User-Upload",
            "filing_type": self.source_type.upper(),
            "fiscal_year": 0,
            "section": self.section,
            "page_num": self.page_num,
            "chunk_type": self.chunk_type,
            "unit_hint": self.unit_hint,
            "source_title": self.source_title,
            "file_sha256": self.file_sha256,
            "is_active": True,
            "text": self.text,
            "token_count": self.token_count,
        }


def compute_bytes_sha256(data: bytes) -> str:
    """Return SHA-256 hex digest of raw uploaded bytes."""
    return hashlib.sha256(data).hexdigest()


def clean_source_title(filename: str) -> str:
    """Derive a clean human-readable source label from a filename."""
    stem = Path(filename).stem.replace("_", " ").replace("-", " ")
    collapsed = re.sub(r"\s+", " ", stem).strip()
    return (collapsed or "Document")[:80]


def _make_chunk(
    *,
    doc_id: UUID,
    source_title: str,
    source_type: str,
    section: str,
    page_num: int,
    chunk_type: Literal["prose", "table"],
    text: str,
    file_sha256: str,
    unit_hint: str | None = None,
) -> UniversalChunk:
    return UniversalChunk(
        doc_id=doc_id,
        chunk_id=uuid4(),
        source_title=source_title,
        source_type=source_type,
        section=section[:64] or "Body",
        page_num=max(1, page_num),
        chunk_type=chunk_type,
        unit_hint=unit_hint,
        file_sha256=file_sha256,
        text=text,
        token_count=count_tokens(text),
    )


def _parse_markdown_or_text(
    text: str,
    *,
    doc_id: UUID,
    source_title: str,
    source_type: str,
    file_sha256: str,
    prose_max_tokens: int,
    prose_overlap_tokens: int,
    table_max_tokens: int,
) -> tuple[list[UniversalChunk], int]:
    chunks: list[UniversalChunk] = []
    current_section = "Overview"
    current_heading: str | None = None
    prose_buffer: list[str] = []
    table_lines: list[str] = []
    approx_page = 1
    chars_seen = 0

    def update_page() -> int:
        return max(1, (chars_seen // 3000) + 1)

    def flush_prose() -> None:
        nonlocal prose_buffer
        if not prose_buffer:
            return
        combined = "\n\n".join(prose_buffer)
        page_num = update_page()
        for piece in chunk_prose(
            combined,
            heading=current_heading,
            max_tokens=prose_max_tokens,
            overlap_tokens=prose_overlap_tokens,
        ):
            chunks.append(
                _make_chunk(
                    doc_id=doc_id,
                    source_title=source_title,
                    source_type=source_type,
                    section=current_section,
                    page_num=page_num,
                    chunk_type="prose",
                    text=piece,
                    file_sha256=file_sha256,
                )
            )
        prose_buffer = []

    def flush_table() -> None:
        nonlocal table_lines
        if not table_lines:
            return
        preceding = " ".join(prose_buffer[-2:]) if prose_buffer else ""
        flush_prose()
        table_md = "\n".join(table_lines).strip()
        table_lines = []
        if not table_md:
            return
        unit_hint = detect_unit_hint(table_md) or detect_unit_hint(preceding)
        page_num = update_page()
        for piece in chunk_markdown_table(
            table_md,
            max_tokens=table_max_tokens,
            unit_hint=unit_hint,
        ):
            chunks.append(
                _make_chunk(
                    doc_id=doc_id,
                    source_title=source_title,
                    source_type=source_type,
                    section=current_section,
                    page_num=page_num,
                    chunk_type="table",
                    text=piece,
                    file_sha256=file_sha256,
                    unit_hint=unit_hint,
                )
            )

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        chars_seen += len(raw_line) + 1

        if stripped.startswith("|") and stripped.endswith("|") and "|" in stripped[1:-1]:
            table_lines.append(stripped)
            continue

        if table_lines:
            flush_table()

        if not stripped:
            continue

        heading_match = _MD_HEADING_RE.match(stripped)
        if heading_match:
            flush_prose()
            raw_heading = heading_match.group(2).strip()
            current_section = normalize_sec_section(raw_heading) or raw_heading[:64]
            current_heading = raw_heading[:120]
            continue

        prose_buffer.append(stripped)

    flush_table()
    flush_prose()
    approx_page = max(1, (chars_seen // 3000) + 1)
    return chunks, approx_page


def _parse_pdf_bytes(
    data: bytes,
    *,
    doc_id: UUID,
    source_title: str,
    file_sha256: str,
    prose_max_tokens: int,
    prose_overlap_tokens: int,
    table_max_tokens: int,
) -> tuple[list[UniversalChunk], int]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    chunks: list[UniversalChunk] = []
    current_section = "Overview"
    current_heading: str | None = None
    prose_buffer: list[str] = []
    table_rows: list[list[str]] = []
    table_page = 1
    buffer_page = 1

    def flush_prose() -> None:
        nonlocal prose_buffer
        if not prose_buffer:
            return
        combined = "\n\n".join(prose_buffer)
        for piece in chunk_prose(
            combined,
            heading=current_heading,
            max_tokens=prose_max_tokens,
            overlap_tokens=prose_overlap_tokens,
        ):
            chunks.append(
                _make_chunk(
                    doc_id=doc_id,
                    source_title=source_title,
                    source_type="pdf",
                    section=current_section,
                    page_num=buffer_page,
                    chunk_type="prose",
                    text=piece,
                    file_sha256=file_sha256,
                )
            )
        prose_buffer = []

    def flush_table() -> None:
        nonlocal table_rows
        if not table_rows:
            return
        if len(table_rows) < 2:
            prose_buffer.append(" ".join(table_rows[0]))
            table_rows = []
            return
        preceding = " ".join(prose_buffer[-2:]) if prose_buffer else ""
        flush_prose()
        table_md = _table_rows_to_markdown(table_rows)
        table_rows = []
        if not table_md:
            return
        unit_hint = detect_unit_hint(table_md) or detect_unit_hint(preceding)
        for piece in chunk_markdown_table(
            table_md,
            max_tokens=table_max_tokens,
            unit_hint=unit_hint,
        ):
            chunks.append(
                _make_chunk(
                    doc_id=doc_id,
                    source_title=source_title,
                    source_type="pdf",
                    section=current_section,
                    page_num=table_page,
                    chunk_type="table",
                    text=piece,
                    file_sha256=file_sha256,
                    unit_hint=unit_hint,
                )
            )

    for page_num, page in enumerate(reader.pages, start=1):
        raw_page = page.extract_text(extraction_mode="layout") or ""
        for raw_line in raw_page.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            cols = [c.strip() for c in _MULTI_SPACE_SPLIT_RE.split(stripped) if c.strip()]
            if len(cols) >= 2:
                if not table_rows:
                    table_page = page_num
                table_rows.append(cols)
                continue
            if table_rows:
                flush_table()
            if len(stripped) <= 140:
                sec = normalize_sec_section(stripped)
                if sec is not None and stripped.lower().startswith("item "):
                    flush_prose()
                    current_section = sec
                    current_heading = stripped[:120]
                    buffer_page = page_num
                    continue
            if not prose_buffer:
                buffer_page = page_num
            prose_buffer.append(stripped)
        flush_table()
        flush_prose()

    return chunks, max(1, len(reader.pages))


def _parse_docx_bytes(
    data: bytes,
    *,
    doc_id: UUID,
    source_title: str,
    file_sha256: str,
    prose_max_tokens: int,
    prose_overlap_tokens: int,
    table_max_tokens: int,
) -> tuple[list[UniversalChunk], int]:
    from docx import Document

    document = Document(io.BytesIO(data))
    chunks: list[UniversalChunk] = []
    current_section = "Overview"
    current_heading: str | None = None
    prose_buffer: list[str] = []

    def flush_prose() -> None:
        nonlocal prose_buffer
        if not prose_buffer:
            return
        combined = "\n\n".join(prose_buffer)
        for piece in chunk_prose(
            combined,
            heading=current_heading,
            max_tokens=prose_max_tokens,
            overlap_tokens=prose_overlap_tokens,
        ):
            chunks.append(
                _make_chunk(
                    doc_id=doc_id,
                    source_title=source_title,
                    source_type="docx",
                    section=current_section,
                    page_num=1,
                    chunk_type="prose",
                    text=piece,
                    file_sha256=file_sha256,
                )
            )
        prose_buffer = []

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name if para.style is not None else "") or ""
        if "heading" in style_name.lower() or "title" in style_name.lower():
            flush_prose()
            current_section = normalize_sec_section(text) or text[:64]
            current_heading = text[:120]
        else:
            prose_buffer.append(text)
    flush_prose()

    for table_idx, tbl in enumerate(document.tables, start=1):
        rows = [[cell.text.strip().replace("\n", " ") for cell in row.cells] for row in tbl.rows]
        rows = [r for r in rows if any(r)]
        table_md = _table_rows_to_markdown(rows)
        if not table_md:
            continue
        unit_hint = detect_unit_hint(table_md)
        for piece in chunk_markdown_table(
            table_md,
            max_tokens=table_max_tokens,
            unit_hint=unit_hint,
        ):
            chunks.append(
                _make_chunk(
                    doc_id=doc_id,
                    source_title=source_title,
                    source_type="docx",
                    section=f"Table {table_idx}",
                    page_num=1,
                    chunk_type="table",
                    text=piece,
                    file_sha256=file_sha256,
                    unit_hint=unit_hint,
                )
            )

    return chunks, 1


def _parse_csv_bytes(
    data: bytes,
    *,
    doc_id: UUID,
    source_title: str,
    file_sha256: str,
    table_max_tokens: int,
) -> tuple[list[UniversalChunk], int]:
    decoded = data.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(decoded))
    rows = [[cell.strip() for cell in row] for row in reader if any(cell.strip() for cell in row)]
    table_md = _table_rows_to_markdown(rows)
    if not table_md:
        return [], 1

    chunks = [
        _make_chunk(
            doc_id=doc_id,
            source_title=source_title,
            source_type="csv",
            section="Data Table",
            page_num=1,
            chunk_type="table",
            text=piece,
            file_sha256=file_sha256,
            unit_hint=detect_unit_hint(table_md),
        )
        for piece in chunk_markdown_table(table_md, max_tokens=table_max_tokens)
    ]
    return chunks, 1


def parse_uploaded_document(
    *,
    filename: str,
    data: bytes,
    doc_id: UUID,
    file_sha256: str,
    title: str | None = None,
    prose_max_tokens: int = 512,
    prose_overlap_tokens: int = 64,
    table_max_tokens: int = 1024,
) -> tuple[list[UniversalChunk], int, str]:
    """Parse raw uploaded bytes into universal chunks, page count, and normalized type."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    source_title = (title or "").strip() or clean_source_title(filename)
    source_type = ext.lstrip(".")

    if ext == ".pdf":
        chunks, pages = _parse_pdf_bytes(
            data,
            doc_id=doc_id,
            source_title=source_title,
            file_sha256=file_sha256,
            prose_max_tokens=prose_max_tokens,
            prose_overlap_tokens=prose_overlap_tokens,
            table_max_tokens=table_max_tokens,
        )
        return chunks, pages, source_type

    if ext == ".docx":
        chunks, pages = _parse_docx_bytes(
            data,
            doc_id=doc_id,
            source_title=source_title,
            file_sha256=file_sha256,
            prose_max_tokens=prose_max_tokens,
            prose_overlap_tokens=prose_overlap_tokens,
            table_max_tokens=table_max_tokens,
        )
        return chunks, pages, source_type

    if ext == ".csv":
        chunks, pages = _parse_csv_bytes(
            data,
            doc_id=doc_id,
            source_title=source_title,
            file_sha256=file_sha256,
            table_max_tokens=table_max_tokens,
        )
        return chunks, pages, source_type

    decoded = data.decode("utf-8-sig", errors="replace")
    chunks, pages = _parse_markdown_or_text(
        decoded,
        doc_id=doc_id,
        source_title=source_title,
        source_type=source_type,
        file_sha256=file_sha256,
        prose_max_tokens=prose_max_tokens,
        prose_overlap_tokens=prose_overlap_tokens,
        table_max_tokens=table_max_tokens,
    )
    return chunks, pages, source_type


def parse_pasted_text(
    *,
    title: str,
    content: str,
    doc_id: UUID,
    file_sha256: str,
    prose_max_tokens: int = 512,
    prose_overlap_tokens: int = 64,
    table_max_tokens: int = 1024,
) -> tuple[list[UniversalChunk], int]:
    """Parse pasted NotebookLM-style text/notes into universal chunks."""
    source_title = title.strip()[:80] or "Notes"
    return _parse_markdown_or_text(
        content,
        doc_id=doc_id,
        source_title=source_title,
        source_type="text",
        file_sha256=file_sha256,
        prose_max_tokens=prose_max_tokens,
        prose_overlap_tokens=prose_overlap_tokens,
        table_max_tokens=table_max_tokens,
    )
