"""IBM Docling layout-aware SEC 10-K parser with header-aware prose chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import UUID, uuid4

import tiktoken
import yaml
from pydantic import BaseModel

from verirag.config import Sector, VeriRAGConfig

_ENCODING = tiktoken.get_encoding("cl100k_base")
_FILENAME_RE = re.compile(
    r"^(?P<ticker>[A-Z]{1,10})_(?P<fiscal_year>\d{4})_(?P<filing_type>10-K(?:-A)?)\.pdf$"
)
_UNIT_HINT_RE = re.compile(
    r"\(\s*(?:\$?\s*in\s+(?:billions|millions|thousands)|in\s+(?:billions|millions|thousands)"
    r"[^)]{0,40})\s*\)",
    re.IGNORECASE,
)
_SEC_ITEM_RE = re.compile(r"\bitem\s+(\d{1,2}[a-z]?)\b", re.IGNORECASE)


class ParsedChunk(BaseModel):
    """Unified chunk metadata and text schema shared across Postgres and Qdrant."""

    doc_id: UUID
    chunk_id: UUID
    ticker: str
    cik: str
    sector: Sector
    filing_type: Literal["10-K", "10-K/A"]
    fiscal_year: int
    section: str
    page_num: int
    chunk_type: Literal["prose", "table"]
    unit_hint: str | None = None
    file_sha256: str
    is_active: bool = False
    text: str
    token_count: int


@dataclass(frozen=True)
class FilingMetadata:
    ticker: str
    cik: str
    sector: Sector
    filing_type: Literal["10-K", "10-K/A"]
    fiscal_year: int


def count_tokens(text: str) -> int:
    """Count approximate tokens using cl100k_base."""
    return len(_ENCODING.encode(text, disallowed_special=()))


def detect_unit_hint(text: str) -> str | None:
    """Extract table unit hint such as 'in millions' or '$ in billions' from text."""
    match = _UNIT_HINT_RE.search(text)
    if match is None:
        return None
    return match.group(0).strip("() ").strip()


def normalize_sec_section(heading: str) -> str | None:
    """Map messy SEC filing headings to canonical 'Item X' labels."""
    match = _SEC_ITEM_RE.search(heading)
    if match is None:
        return None
    return f"Item {match.group(1).upper()}"


def chunk_markdown_table(
    table_md: str,
    *,
    max_tokens: int = 1024,
    unit_hint: str | None = None,
) -> list[str]:
    """Chunk a Markdown table strictly on row boundaries without splitting mid-row.

    Prepends the optional unit banner and the table header + separator rows to every
    chunk and continuation chunk.
    """
    lines = [line.rstrip() for line in table_md.splitlines() if line.strip()]
    if not lines:
        return []

    effective_hint = unit_hint or detect_unit_hint(table_md)
    banner = f"*({effective_hint})*\n\n" if effective_hint else ""

    if len(lines) < 3 or not lines[1].lstrip().startswith("|"):
        joined_lines = "\n".join(lines)
        full_text = f"{banner}{joined_lines}".strip()
        return [full_text]

    header_row = lines[0]
    separator_row = lines[1]
    data_rows = lines[2:]
    prefix = f"{banner}{header_row}\n{separator_row}"
    prefix_tokens = count_tokens(prefix)

    chunks: list[str] = []
    current_rows: list[str] = []
    current_tokens = prefix_tokens

    for row in data_rows:
        row_tokens = count_tokens(row) + 1
        if current_rows and current_tokens + row_tokens > max_tokens:
            chunks.append("\n".join([prefix, *current_rows]))
            current_rows = [row]
            current_tokens = prefix_tokens + row_tokens
        else:
            current_rows.append(row)
            current_tokens += row_tokens

    if current_rows:
        chunks.append("\n".join([prefix, *current_rows]))
    elif not chunks:
        chunks.append(prefix)

    return chunks


def parse_filing_metadata(
    pdf_path: Path,
    cfg: VeriRAGConfig,
    manifest_path: Path | None = None,
) -> FilingMetadata:
    """Resolve SEC filing metadata from optional manifest.yaml or filename convention.

    Expected filename pattern: {TICKER}_{FY}_{10-K|10-K-A}.pdf
    """
    if manifest_path is not None and manifest_path.is_file():
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        entry = manifest.get(pdf_path.name)
        if isinstance(entry, dict):
            return FilingMetadata(
                ticker=str(entry["ticker"]).upper(),
                cik=str(entry["cik"]),
                sector=entry["sector"],
                filing_type=entry["filing_type"],
                fiscal_year=int(entry["fiscal_year"]),
            )

    match = _FILENAME_RE.match(pdf_path.name)
    if match is None:
        raise ValueError(
            f"Cannot infer filing metadata from '{pdf_path.name}'. "
            "Expected '{TICKER}_{FY}_{10-K|10-K-A}.pdf' or an entry in manifest.yaml."
        )

    ticker = match.group("ticker")
    fiscal_year = int(match.group("fiscal_year"))
    raw_type = match.group("filing_type")
    filing_type: Literal["10-K", "10-K/A"] = "10-K/A" if raw_type == "10-K-A" else "10-K"

    if ticker not in cfg.corpus.sectors or ticker not in cfg.corpus.ciks:
        raise ValueError(f"Unknown ticker '{ticker}' (missing sector or CIK in config.yaml).")

    return FilingMetadata(
        ticker=ticker,
        cik=cfg.corpus.ciks[ticker],
        sector=cfg.corpus.sectors[ticker],
        filing_type=filing_type,
        fiscal_year=fiscal_year,
    )


def _split_oversized_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    tokens = _ENCODING.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return [text]
    step = max(1, max_tokens - overlap_tokens)
    chunks: list[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + max_tokens]
        piece = _ENCODING.decode(window).strip()
        if piece:
            chunks.append(piece)
        if start + max_tokens >= len(tokens):
            break
    return chunks


def chunk_prose(
    text: str,
    *,
    heading: str | None = None,
    max_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[str]:
    """Recursively split prose on paragraph/sentence boundaries with token overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []

    prefix = f"## {heading.strip()}\n\n" if heading and heading.strip() else ""
    prefix_tokens = count_tokens(prefix) if prefix else 0
    body_budget = max(64, max_tokens - prefix_tokens)

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if count_tokens(para) <= body_budget:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if count_tokens(sent) <= body_budget:
                    units.append(sent)
                else:
                    units.extend(_split_oversized_text(sent, body_budget, overlap_tokens))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_tokens = 0

    for unit in units:
        u_tokens = count_tokens(unit)
        if current_parts and current_tokens + u_tokens > body_budget:
            body = "\n\n".join(current_parts).strip()
            chunks.append(f"{prefix}{body}" if prefix else body)

            # Carry trailing overlap tokens into the next chunk
            overlap_parts: list[str] = []
            carried = 0
            for prev in reversed(current_parts):
                p_tok = count_tokens(prev)
                if carried + p_tok > overlap_tokens and overlap_parts:
                    break
                overlap_parts.insert(0, prev)
                carried += p_tok
                if carried >= overlap_tokens:
                    break
            current_parts = overlap_parts
            current_tokens = carried

        current_parts.append(unit)
        current_tokens += u_tokens

    if current_parts:
        body = "\n\n".join(current_parts).strip()
        chunks.append(f"{prefix}{body}" if prefix else body)

    return chunks


class DoclingFilingParser:
    """Wraps IBM Docling DocumentConverter to emit structured prose and table chunks."""

    def __init__(
        self,
        *,
        prose_max_tokens: int = 512,
        prose_overlap_tokens: int = 64,
        table_max_tokens: int = 1024,
        converter: Any | None = None,
    ) -> None:
        self.prose_max_tokens = prose_max_tokens
        self.prose_overlap_tokens = prose_overlap_tokens
        self.table_max_tokens = table_max_tokens
        self._converter = converter

    def _get_converter(self) -> Any:
        if self._converter is None:
            from docling.document_converter import DocumentConverter

            self._converter = DocumentConverter()
        return self._converter

    def parse_pdf(
        self,
        pdf_path: Path,
        *,
        doc_id: UUID,
        metadata: FilingMetadata,
        file_sha256: str,
    ) -> list[ParsedChunk]:
        """Convert a PDF filing with IBM Docling into structured ParsedChunk records."""
        converter = self._get_converter()
        result = converter.convert(str(pdf_path))
        document = result.document

        chunks: list[ParsedChunk] = []
        current_section = "Overview"
        current_heading: str | None = None
        prose_buffer: list[str] = []
        buffer_page = 1

        def flush_prose() -> None:
            nonlocal prose_buffer
            if not prose_buffer:
                return
            combined = "\n\n".join(prose_buffer)
            for piece in chunk_prose(
                combined,
                heading=current_heading,
                max_tokens=self.prose_max_tokens,
                overlap_tokens=self.prose_overlap_tokens,
            ):
                chunks.append(
                    ParsedChunk(
                        doc_id=doc_id,
                        chunk_id=uuid4(),
                        ticker=metadata.ticker,
                        cik=metadata.cik,
                        sector=metadata.sector,
                        filing_type=metadata.filing_type,
                        fiscal_year=metadata.fiscal_year,
                        section=current_section,
                        page_num=buffer_page,
                        chunk_type="prose",
                        unit_hint=None,
                        file_sha256=file_sha256,
                        is_active=False,
                        text=piece,
                        token_count=count_tokens(piece),
                    )
                )
            prose_buffer = []

        for item, _level in document.iterate_items():
            label = str(getattr(item, "label", "")).lower()
            prov = getattr(item, "prov", None) or []
            page_num = int(getattr(prov[0], "page_no", 1)) if prov else buffer_page

            if "table" in label and hasattr(item, "export_to_markdown"):
                preceding_context = " ".join(prose_buffer[-2:]) if prose_buffer else ""
                flush_prose()
                table_md = str(item.export_to_markdown(doc=document)).strip()
                if not table_md:
                    continue
                unit_hint = (
                    detect_unit_hint(table_md)
                    or detect_unit_hint(preceding_context)
                    or (detect_unit_hint(current_heading) if current_heading else None)
                )
                for table_chunk in chunk_markdown_table(
                    table_md,
                    max_tokens=self.table_max_tokens,
                    unit_hint=unit_hint,
                ):
                    chunks.append(
                        ParsedChunk(
                            doc_id=doc_id,
                            chunk_id=uuid4(),
                            ticker=metadata.ticker,
                            cik=metadata.cik,
                            sector=metadata.sector,
                            filing_type=metadata.filing_type,
                            fiscal_year=metadata.fiscal_year,
                            section=current_section,
                            page_num=page_num,
                            chunk_type="table",
                            unit_hint=unit_hint,
                            file_sha256=file_sha256,
                            is_active=False,
                            text=table_chunk,
                            token_count=count_tokens(table_chunk),
                        )
                    )
                buffer_page = page_num
                continue

            raw_text = str(getattr(item, "text", "") or "").strip()
            if not raw_text:
                continue

            if "heading" in label or "title" in label:
                flush_prose()
                canonical_section = normalize_sec_section(raw_text)
                if canonical_section is not None:
                    current_section = canonical_section
                current_heading = raw_text[:160]
                buffer_page = page_num
            else:
                if not prose_buffer:
                    buffer_page = page_num
                prose_buffer.append(raw_text)

        flush_prose()
        return chunks
