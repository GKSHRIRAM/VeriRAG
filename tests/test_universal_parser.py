"""Unit tests for the universal NotebookLM-style document parser."""

from __future__ import annotations

import io
from uuid import uuid4

import pytest
from docx import Document

from verirag.ingest.universal_parser import (
    clean_source_title,
    parse_pasted_text,
    parse_uploaded_document,
)


def test_clean_source_title() -> None:
    assert clean_source_title("my_research-notes_v2.md") == "my research notes v2"


def test_parse_markdown_with_headings_and_table() -> None:
    md = (
        "# Product Roadmap\n\n"
        "We are launching universal RAG ingestion in Q1.\n\n"
        "## Metrics (in millions)\n\n"
        "| Quarter | Users | Revenue |\n"
        "| :--- | ---: | ---: |\n"
        "| Q1 | 12 | 4.5 |\n"
        "| Q2 | 28 | 9.8 |\n"
    )
    chunks, pages, source_type = parse_uploaded_document(
        filename="roadmap.md",
        data=md.encode("utf-8"),
        doc_id=uuid4(),
        file_sha256="1" * 64,
    )
    assert source_type == "md"
    assert pages >= 1
    assert any(c.chunk_type == "prose" and c.section == "Product Roadmap" for c in chunks)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert "Q1 | 12 | 4.5" in table_chunks[0].text
    payload = table_chunks[0].to_payload()
    assert payload["sector"] == "User-Upload"
    assert payload["source_title"] == "roadmap"
    assert payload["fiscal_year"] == 0


def test_parse_csv_produces_atomic_table_chunks() -> None:
    csv_bytes = b"Product,Region,Sales\nAlpha,US,1200\nBeta,EU,950\n"
    chunks, pages, source_type = parse_uploaded_document(
        filename="sales_q4.csv",
        data=csv_bytes,
        doc_id=uuid4(),
        file_sha256="2" * 64,
    )
    assert source_type == "csv"
    assert pages == 1
    assert len(chunks) == 1
    assert chunks[0].chunk_type == "table"
    assert "| Alpha | US | 1200 |" in chunks[0].text


def test_parse_docx_with_heading_and_table() -> None:
    doc = Document()
    doc.add_heading("Architecture Notes", level=1)
    doc.add_paragraph("Hybrid retrieval combines dense embeddings with BM25.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Component"
    table.cell(0, 1).text = "Role"
    table.cell(1, 0).text = "Qdrant"
    table.cell(1, 1).text = "Hybrid RRF search"
    buf = io.BytesIO()
    doc.save(buf)

    chunks, _pages, source_type = parse_uploaded_document(
        filename="arch_notes.docx",
        data=buf.getvalue(),
        doc_id=uuid4(),
        file_sha256="3" * 64,
    )
    assert source_type == "docx"
    assert any(c.section == "Architecture Notes" and "BM25" in c.text for c in chunks)
    assert any(c.chunk_type == "table" and "Qdrant" in c.text for c in chunks)


def test_parse_pasted_text_and_unsupported_extension() -> None:
    chunks, pages = parse_pasted_text(
        title="Meeting Notes",
        content="# Decisions\n\nSwitch to Coarena 1M context window for universal RAG.",
        doc_id=uuid4(),
        file_sha256="4" * 64,
    )
    assert pages == 1
    assert len(chunks) == 1
    assert chunks[0].source_title == "Meeting Notes"
    assert "Coarena" in chunks[0].text

    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_uploaded_document(
            filename="virus.exe",
            data=b"nope",
            doc_id=uuid4(),
            file_sha256="5" * 64,
        )
