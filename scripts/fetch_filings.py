"""Download official SEC EDGAR 10-K filings as local PDFs and optional 10-K/A fixture."""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import warnings
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from verirag.config import load_config

SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_ARCHIVES_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_no_nodash}/{doc}"
DEFAULT_USER_AGENT = "VeriRAG Research HobbyProject (contact@example.com)"

KEY_SECTION_PATTERN = re.compile(
    r"(item\s+1a\.?\s+risk\s+factors|item\s+7\.?\s+management|item\s+8\.?\s+financial\s+statements)",
    re.IGNORECASE,
)

# Ordered GAAP concept candidates per canonical financial metric (in USD)
XBRL_CONCEPT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss",),
    "rd_expense": ("ResearchAndDevelopmentExpense",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
    "cash_and_equivalents": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
}

_INSTANT_METRICS = {"cash_and_equivalents"}

_METRIC_LABELS: dict[str, str] = {
    "revenue": "Total Revenue",
    "operating_income": "Operating Income",
    "net_income": "Net Income",
    "rd_expense": "Research & Development Expense",
    "operating_cash_flow": "Net Cash from Operating Activities",
    "capex": "Capital Expenditures",
    "cash_and_equivalents": "Cash and Cash Equivalents",
}


def _xml_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _fetch_json(client: httpx.Client, url: str) -> dict[str, Any]:
    response = client.get(url)
    response.raise_for_status()
    return dict(response.json())


def find_10k_filing(
    submissions: dict[str, Any],
    fiscal_year: int,
) -> dict[str, str] | None:
    """Locate the primary Form 10-K filing metadata for a given fiscal year."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms: list[str] = recent.get("form", [])
    report_dates: list[str] = recent.get("reportDate", [])
    filing_dates: list[str] = recent.get("filingDate", [])
    accessions: list[str] = recent.get("accessionNumber", [])
    primary_docs: list[str] = recent.get("primaryDocument", [])

    candidates: list[dict[str, str]] = []
    for form, report_date, filing_date, accession, doc in zip(
        forms, report_dates, filing_dates, accessions, primary_docs, strict=False
    ):
        if form != "10-K":
            continue
        if report_date.startswith(str(fiscal_year)):
            candidates.append(
                {
                    "form": form,
                    "report_date": report_date,
                    "filing_date": filing_date,
                    "accession_number": accession,
                    "primary_document": doc,
                }
            )
    if not candidates:
        return None
    candidates.sort(key=lambda item: item["filing_date"], reverse=True)
    return candidates[0]


def extract_xbrl_metrics_for_year(
    companyfacts: dict[str, Any],
    fiscal_year: int,
) -> dict[str, float]:
    """Extract canonical annual 10-K GAAP metrics (in USD millions) from XBRL companyfacts."""
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    extracted: dict[str, float] = {}

    for metric, concepts in XBRL_CONCEPT_CANDIDATES.items():
        is_instant = metric in _INSTANT_METRICS
        for concept in concepts:
            entries = us_gaap.get(concept, {}).get("units", {}).get("USD", [])
            if not entries:
                continue
            matches: list[dict[str, Any]] = []
            for entry in entries:
                if entry.get("form") != "10-K":
                    continue
                end = str(entry.get("end", ""))
                if not end.startswith(str(fiscal_year)):
                    continue
                if is_instant:
                    if entry.get("fp") == "FY":
                        matches.append(entry)
                else:
                    start = str(entry.get("start", ""))
                    if entry.get("fp") == "FY" and start:
                        matches.append(entry)
            if matches:
                # Prefer full-year ~365d duration when multiple FY entries exist, latest filed
                if not is_instant:
                    frame_matches = [m for m in matches if m.get("frame") == f"CY{fiscal_year}"]
                    matches = frame_matches or matches
                matches.sort(
                    key=lambda m: (str(m.get("filed", "")), str(m.get("end", ""))),
                    reverse=True,
                )
                val_usd = float(matches[0]["val"])
                extracted[metric] = round(val_usd / 1_000_000.0, 2)
                break
    return extracted


def _build_xbrl_summary_table(
    ticker: str,
    fiscal_year: int,
    metrics_curr: dict[str, float],
    metrics_prev: dict[str, float],
) -> list[Any]:
    styles = getSampleStyleSheet()
    heading_style = ParagraphStyle(
        "Item8Heading",
        parent=styles["Heading2"],
        fontSize=11,
        spaceBefore=10,
        spaceAfter=4,
        textColor=colors.HexColor("#0f3d66"),
    )
    note_style = ParagraphStyle(
        "UnitNote",
        parent=styles["BodyText"],
        fontSize=8,
        spaceAfter=4,
    )
    cell_style = ParagraphStyle("SummaryCell", parent=styles["BodyText"], fontSize=7.2, leading=9)

    rows = [
        [
            Paragraph("<b>Line Item</b>", cell_style),
            Paragraph(f"<b>FY{fiscal_year} ($M)</b>", cell_style),
            Paragraph(f"<b>FY{fiscal_year - 1} ($M)</b>", cell_style),
        ]
    ]
    for metric, label in _METRIC_LABELS.items():
        if metric not in metrics_curr and metric not in metrics_prev:
            continue
        curr_str = f"{metrics_curr[metric]:,.2f}" if metric in metrics_curr else "N/A"
        prev_str = f"{metrics_prev[metric]:,.2f}" if metric in metrics_prev else "N/A"
        rows.append(
            [
                Paragraph(label, cell_style),
                Paragraph(curr_str, cell_style),
                Paragraph(prev_str, cell_style),
            ]
        )

    if len(rows) <= 1:
        return []

    tbl = Table(rows, colWidths=[3.7 * inch, 1.7 * inch, 1.7 * inch], repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f1")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return [
        Paragraph("Item 8. Financial Statements and Supplementary Data", heading_style),
        Paragraph(
            f"{ticker} Consolidated GAAP Summary from SEC EDGAR XBRL Filings (in millions).",
            note_style,
        ),
        tbl,
        Spacer(1, 0.14 * inch),
    ]


def html_filing_to_pdf(
    html_bytes: bytes,
    output_path: Path,
    *,
    ticker: str,
    fiscal_year: int,
    filing_type: str = "10-K",
    max_elements: int = 1200,
    xbrl_curr: dict[str, float] | None = None,
    xbrl_prev: dict[str, float] | None = None,
) -> None:
    """Convert SEC EDGAR HTML filing content into a clean, table-preserving PDF."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html_bytes, "lxml")

    for tag in soup(["script", "style", "noscript", "ix:header", "ix:hidden"]):
        tag.decompose()

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FilingTitle",
        parent=styles["Heading1"],
        fontSize=14,
        spaceAfter=10,
        textColor=colors.HexColor("#1a1a1a"),
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=10.5,
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#0f3d66"),
    )
    body_style = ParagraphStyle(
        "BodyCompact",
        parent=styles["BodyText"],
        fontSize=7.8,
        leading=9.6,
        spaceAfter=3,
    )
    cell_style = ParagraphStyle(
        "CellCompact",
        parent=styles["BodyText"],
        fontSize=6.2,
        leading=7.4,
    )

    story: list[Any] = [
        Paragraph(_xml_escape(f"{ticker} SEC Form {filing_type} - FY{fiscal_year}"), title_style),
        Spacer(1, 0.08 * inch),
    ]

    if xbrl_curr or xbrl_prev:
        story.extend(
            _build_xbrl_summary_table(
                ticker,
                fiscal_year,
                xbrl_curr or {},
                xbrl_prev or {},
            )
        )

    emitted = 0
    seen_texts: set[str] = set()
    for elem in soup.find_all(["h1", "h2", "h3", "p", "table"]):
        if emitted >= max_elements:
            break
        if elem.find_parent("table") is not None:
            continue

        if elem.name in {"h1", "h2", "h3"}:
            txt = _clean_text(elem.get_text(" ", strip=True))
            if len(txt) < 3 or txt in seen_texts:
                continue
            seen_texts.add(txt)
            story.append(Paragraph(_xml_escape(txt[:240]), heading_style))
            emitted += 1
        elif elem.name == "p":
            txt = _clean_text(elem.get_text(" ", strip=True))
            if len(txt) < 25 or txt in seen_texts:
                continue
            seen_texts.add(txt)
            if KEY_SECTION_PATTERN.search(txt) and len(txt) < 160:
                story.append(Paragraph(_xml_escape(txt), heading_style))
            else:
                story.append(Paragraph(_xml_escape(txt[:1600]), body_style))
            emitted += 1
        elif elem.name == "table":
            rows_data: list[list[str]] = []
            for tr in elem.find_all("tr", recursive=True)[:60]:
                cells = [
                    _clean_text(td.get_text(" ", strip=True))
                    for td in tr.find_all(["th", "td"], recursive=False)
                ]
                cells = [c for c in cells if c]
                if len(cells) >= 2:
                    rows_data.append(cells[:8])
            if len(rows_data) < 2:
                continue
            max_cols = max(len(r) for r in rows_data)
            normalized = [r + [""] * (max_cols - len(r)) for r in rows_data]
            col_width = (7.1 * inch) / max_cols
            table_flow = [
                [Paragraph(_xml_escape(cell[:90]), cell_style) for cell in row]
                for row in normalized
            ]
            tbl = Table(table_flow, colWidths=[col_width] * max_cols, repeatRows=1)
            tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf0f6")),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 3),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                        ("TOPPADDING", (0, 0), (-1, -1), 2),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                    ]
                )
            )
            story.append(Spacer(1, 0.06 * inch))
            story.append(tbl)
            story.append(Spacer(1, 0.08 * inch))
            emitted += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"{ticker} FY{fiscal_year} {filing_type}",
    )
    doc.build(story)


def build_amendment_fixture(
    output_path: Path,
    *,
    ticker: str = "NVDA",
    fiscal_year: int = 2025,
) -> Path:
    """Create a deterministic SEC Form 10-K/A fixture PDF for revision testing."""
    buf = io.BytesIO()
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=letter, title=f"{ticker} FY{fiscal_year} 10-K/A")
    story: list[Any] = [
        Paragraph(f"{ticker} SEC Form 10-K/A - FY{fiscal_year} Amendment No. 1", styles["Title"]),
        Spacer(1, 0.15 * inch),
        Paragraph("Item 8. Financial Statements and Supplementary Data", styles["Heading2"]),
        Paragraph(
            f"This Form 10-K/A amends {ticker}'s Annual Report for FY{fiscal_year} "
            "to restate supplemental segment disclosure notes (in millions).",
            styles["BodyText"],
        ),
        Spacer(1, 0.1 * inch),
        Table(
            [
                ["Line Item (in millions)", f"FY{fiscal_year}", f"FY{fiscal_year - 1}"],
                ["Amended Supplemental Note Revenue", "130,497", "60,922"],
                ["Amendment Status", "Active Revision", "Superseded"],
            ],
            colWidths=[3.5 * inch, 1.5 * inch, 1.5 * inch],
            repeatRows=1,
        ),
    ]
    doc.build(story)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(buf.getvalue())
    return output_path


def download_filings(
    *,
    tickers: list[str],
    years: list[int],
    output_dir: Path,
    user_agent: str,
    max_elements: int = 1200,
    force: bool = False,
    with_amendment_fixture: bool = False,
    dump_facts_path: Path | None = None,
) -> list[Path]:
    """Download SEC EDGAR 10-K filings for requested tickers and fiscal years."""
    cfg = load_config()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    all_facts: dict[str, dict[str, dict[str, float]]] = {}

    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    with httpx.Client(headers=headers, timeout=60.0, follow_redirects=True) as client:
        for ticker in tickers:
            cik = cfg.corpus.ciks.get(ticker)
            if not cik:
                print(f"[SKIP] No CIK configured for {ticker}")
                continue

            sub_url = SEC_SUBMISSIONS_URL.format(cik=cik)
            facts_url = SEC_COMPANYFACTS_URL.format(cik=cik)
            print(f"[FETCH] Submissions & XBRL facts for {ticker} (CIK {cik})...")
            submissions = _fetch_json(client, sub_url)
            time.sleep(0.15)
            companyfacts = _fetch_json(client, facts_url)
            time.sleep(0.15)

            ticker_facts: dict[str, dict[str, float]] = {}
            for fy in sorted({y for year in years for y in (year - 1, year)}):
                ticker_facts[str(fy)] = extract_xbrl_metrics_for_year(companyfacts, fy)
            all_facts[ticker] = ticker_facts

            cik_int = str(int(cik))
            for fy in years:
                target = output_dir / f"{ticker}_{fy}_10-K.pdf"
                if target.is_file() and not force:
                    print(f"[EXISTS] {target}")
                    saved.append(target)
                    continue
                filing = find_10k_filing(submissions, fy)
                if filing is None:
                    print(f"[MISS] No 10-K found for {ticker} FY{fy}")
                    continue
                acc_nodash = filing["accession_number"].replace("-", "")
                doc_url = SEC_ARCHIVES_URL.format(
                    cik_int=cik_int,
                    accession_no_nodash=acc_nodash,
                    doc=filing["primary_document"],
                )
                print(f"[DOWNLOAD] {ticker} FY{fy} from {doc_url}")
                resp = client.get(doc_url)
                resp.raise_for_status()
                time.sleep(0.2)

                if filing["primary_document"].lower().endswith(".pdf"):
                    target.write_bytes(resp.content)
                else:
                    html_filing_to_pdf(
                        resp.content,
                        target,
                        ticker=ticker,
                        fiscal_year=fy,
                        filing_type="10-K",
                        max_elements=max_elements,
                        xbrl_curr=ticker_facts.get(str(fy)),
                        xbrl_prev=ticker_facts.get(str(fy - 1)),
                    )
                print(f"[SAVED] {target} ({target.stat().st_size:,} bytes)")
                saved.append(target)

    if dump_facts_path is not None:
        dump_facts_path.parent.mkdir(parents=True, exist_ok=True)
        dump_facts_path.write_text(json.dumps(all_facts, indent=2), encoding="utf-8")
        print(f"[FACTS] Wrote verified XBRL metrics to {dump_facts_path}")

    if with_amendment_fixture:
        fixtures_dir = output_dir.parent / "fixtures"
        fixture_path = fixtures_dir / f"{tickers[0]}_{years[-1]}_10-K-A.pdf"
        build_amendment_fixture(fixture_path, ticker=tickers[0], fiscal_year=years[-1])
        print(f"[FIXTURE] {fixture_path}")
        saved.append(fixture_path)

    return saved


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Fetch SEC EDGAR 10-K filings for VeriRAG.")
    parser.add_argument("--tickers", nargs="+", default=cfg.corpus.tickers)
    parser.add_argument("--years", nargs="+", type=int, default=cfg.corpus.fiscal_years)
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw_pdfs"))
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    parser.add_argument("--max-elements", type=int, default=1200)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--with-amendment-fixture", action="store_true")
    parser.add_argument("--dump-facts", type=Path, default=None)
    args = parser.parse_args()

    download_filings(
        tickers=[t.upper() for t in args.tickers],
        years=args.years,
        output_dir=args.output_dir,
        user_agent=args.user_agent,
        max_elements=args.max_elements,
        force=args.force,
        with_amendment_fixture=args.with_amendment_fixture,
        dump_facts_path=args.dump_facts,
    )


if __name__ == "__main__":
    main()
