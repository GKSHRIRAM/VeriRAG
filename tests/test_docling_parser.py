"""Unit tests for Docling parser, prose overlap, table atomicity, and SEC headings."""

from __future__ import annotations

from pathlib import Path

import pytest

from verirag.config import load_config
from verirag.ingest.docling_parser import (
    chunk_markdown_table,
    chunk_prose,
    count_tokens,
    detect_unit_hint,
    normalize_sec_section,
    parse_filing_metadata,
)


def test_parse_filing_metadata_standard_and_amendment() -> None:
    cfg = load_config("config.yaml")

    meta_10k = parse_filing_metadata(Path("data/raw_pdfs/NVDA_2025_10-K.pdf"), cfg)
    assert meta_10k.ticker == "NVDA"
    assert meta_10k.cik == "0001045810"
    assert meta_10k.sector == "Big-Tech"
    assert meta_10k.filing_type == "10-K"
    assert meta_10k.fiscal_year == 2025

    meta_amend = parse_filing_metadata(Path("data/raw_pdfs/PYPL_2024_10-K-A.pdf"), cfg)
    assert meta_amend.ticker == "PYPL"
    assert meta_amend.sector == "FinTech"
    assert meta_amend.filing_type == "10-K/A"
    assert meta_amend.fiscal_year == 2024

    with pytest.raises(ValueError, match="Cannot infer"):
        parse_filing_metadata(Path("random_report.pdf"), cfg)

    with pytest.raises(ValueError, match="Unknown ticker"):
        parse_filing_metadata(Path("ZZZZ_2025_10-K.pdf"), cfg)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ITEM 1A. RISK FACTORS", "Item 1A"),
        ("Item 7 — Management's Discussion and Analysis", "Item 7"),
        ("ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA", "Item 8"),
        ("Item 7A. Quantitative and Qualitative Disclosures", "Item 7A"),
        ("Total Revenue Breakdown", None),
    ],
)
def test_normalize_sec_section(raw: str, expected: str | None) -> None:
    assert normalize_sec_section(raw) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Consolidated Statements of Income (in millions, except per share data)", "in millions"),
        ("Balance Sheet ($ in billions)", "$ in billions"),
        ("Note 4: Summary of Accounts (in thousands)", "in thousands"),
        ("Risk factor discussion without unit table", None),
    ],
)
def test_detect_unit_hint(text: str, expected: str | None) -> None:
    hint = detect_unit_hint(text)
    if expected is None:
        assert hint is None
    else:
        assert hint is not None
        assert expected.lower() in hint.lower()


def test_prose_chunking_respects_max_tokens_and_overlap() -> None:
    sentences = [
        f"Sentence {i}: Operating revenue increased steadily across enterprise cloud segments."
        for i in range(1, 55)
    ]
    text = "\n\n".join(sentences)
    chunks = chunk_prose(
        text,
        heading="Item 7 Discussion",
        max_tokens=180,
        overlap_tokens=40,
    )
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.startswith("## Item 7 Discussion")
        assert count_tokens(chunk) <= 185

    # Overlap check: trailing sentence of chunk 0 should appear in chunk 1
    tail_line = chunks[0].splitlines()[-1]
    assert tail_line in chunks[1]


def test_table_chunking_preserves_rows_headers_and_unit_banner() -> None:
    header = "| Line Item | FY2025 | FY2024 | FY2023 |"
    sep = "| :--- | ---: | ---: | ---: |"
    rows = [
        f"| Segment Revenue Line Item Number {i:02d} (Consolidated) | "
        f"{10000 + i * 100:,} | {9000 + i * 90:,} | {8000 + i * 80:,} |"
        for i in range(1, 35)
    ]
    table_md = "\n".join([header, sep, *rows])

    chunks = chunk_markdown_table(table_md, max_tokens=260, unit_hint="in millions")
    assert len(chunks) >= 2

    reconstructed_data_rows: list[str] = []
    for chunk in chunks:
        assert "*(in millions)*" in chunk
        assert header in chunk
        assert sep in chunk
        for line in chunk.splitlines():
            if line.startswith("| Segment Revenue"):
                assert line.endswith("|")
                reconstructed_data_rows.append(line)

    # Zero dropped or split data rows
    assert reconstructed_data_rows == rows


def test_fast_layout_parser_extracts_item8_table_and_units(tmp_path: Path) -> None:
    from uuid import uuid4

    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

    from verirag.ingest.docling_parser import DoclingFilingParser

    real_pdf = Path("data/raw_pdfs/NVDA_2025_10-K.pdf")
    if real_pdf.is_file():
        pdf_path = real_pdf
    else:
        pdf_path = tmp_path / "NVDA_2025_10-K.pdf"
        styles = getSampleStyleSheet()
        doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
        doc.build(
            [
                Paragraph(
                    "Item 8. Financial Statements and Supplementary Data", styles["Heading2"]
                ),
                Paragraph("Consolidated GAAP Summary (in millions).", styles["BodyText"]),
                Spacer(1, 0.1 * inch),
                Table(
                    [
                        ["Line Item", "FY2025 ($M)", "FY2024 ($M)"],
                        ["Total Revenue", "130,497.00", "60,922.00"],
                        ["Operating Income", "81,453.00", "32,972.00"],
                    ],
                    colWidths=[3.2 * inch, 1.8 * inch, 1.8 * inch],
                ),
            ]
        )

    cfg = load_config("config.yaml")
    metadata = parse_filing_metadata(pdf_path, cfg)
    parser = DoclingFilingParser(backend="fast_layout")
    chunks = parser.parse_pdf(
        pdf_path,
        doc_id=uuid4(),
        metadata=metadata,
        file_sha256="f" * 64,
    )

    assert len(chunks) > 0
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) >= 1
    rev_chunks = [c for c in table_chunks if "130,497" in c.text]
    assert len(rev_chunks) >= 1
    assert rev_chunks[0].section == "Item 8"
    assert rev_chunks[0].unit_hint is not None
    assert "millions" in rev_chunks[0].unit_hint.lower()
