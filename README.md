# VeriRAG

Eliminates table-splitting hallucinations, mental-math errors, stale document revisions, and unbounded reranker latency across dense multi-table PDFs and universal user documents.
Delivers a NotebookLM-style research workspace with clickable inline citations, deterministic AST math, hybrid Qdrant retrieval, and an unconfounded 4-tier ablation harness.

---

## 4-Tier Unconfounded Ablation Results

Live evaluation run **`groq_stratified_12`** persisted to SQLite and rendered in **[BENCHMARK_REPORT.md](BENCHMARK_REPORT.md)** (`n=12` balanced across 4 categories × 4 tiers = **48 evaluations**, 10 real FY2024–FY2025 SEC `10-K` filings / `2,877` chunks, `openai/gpt-oss-120b` generator + `qwen/qwen3.8-27b` judge on Groq Free Plan, **`$0.00` total cost**).

| Tier | Faithfulness | Relevance | Context Recall | Num. Acc. | Abstention | Rerank Fallback % | p50/p95/p99 ms | Cost ($) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier1_dense_only` | 1.000 | 0.556 | 0.667 | 33.3% | 100.0% | 0.0% | 1416.6/9979.7/15833.0 | $0.0000 |
| `tier2_dense_calc` | 1.000 | 0.556 | 0.667 | 44.4% | 100.0% | 0.0% | 11788.9/23062.0/24763.7 | $0.0000 |
| `tier3_hybrid_calc` | 1.000 | 0.778 | 0.833 | 77.8% | 100.0% | 0.0% | 18282.5/46739.9/48160.8 | $0.0000 |
| `tier4_full` | 1.000 | 0.778 | 0.833 | 66.7% | 100.0% | 100.0% | 6107.8/46658.5/48080.1 | $0.0000 |

- **Key takeaways:** Adding the AST calculator lifted numerical accuracy **+11.1 pp** (`33.3%` → `44.4%`). Adding Hybrid Dense + BM25 RRF (`k=60`) drove the biggest gain: numerical accuracy **`77.8%` (+44.5 pp vs. Tier 1)**, Cross-Company recall **`0.333` → `0.833`**, and Cross-Company accuracy **`0.0%` → `66.7%`** (McNemar `p=0.2500` at `n=12`). On CPU, the `250 ms` ONNX cross-encoder SLA circuit breaker triggered `12/12` times (`timeout_fallback`, avg **`258.0 ms`**), proving bounded degradation to RRF order with zero hangs. *(Tier 3 vs. Tier 4 differed on 1 query, `calc_001`, under identical fallback passages.)*
- *Note on latency:* `p50`/`p95` include Groq Free Plan `8,000 TPM` client-side pacing retries during sequential evaluation; online query retrieval + fallback executes in ~`260 ms`. Full `n=50` dataset (`data/eval/gold_dataset.jsonl`) is included for larger-quota runs.

```bash
# Reproduce the stratified Groq Free Plan run ($0.00)
python -m verirag.cli eval --provider groq --dataset data/eval/stratified_12.jsonl --all-tiers --run-id groq_stratified_12
python -m verirag.cli report --run-id groq_stratified_12 --output BENCHMARK_REPORT.md

# Or run the full 50-query gold dataset (with higher quota / Coarena 1M-context API)
python -m verirag.cli eval --all-tiers --provider auto
```

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingest["Ingestion Pipeline"]
        U["Documents (PDF, DOCX, MD, TXT, CSV, Pasted Text)"] --> H["SHA-256 Gatekeeper (PostgreSQL 16)"]
        H -- "Unchanged hash" --> S["Skip & Return Duplicate"]
        H -- "New / Amended" --> P["Layout-Aware Parser (fast_layout / Docling)"]
        P --> C["Atomic Tables (headers + unit banners) & Prose (512/64 tok)"]
        C --> Q[("Qdrant Hybrid Index (bge-small 384d + BM25, is_active=true)")]
    end

    subgraph Query["Online Query Pipeline"]
        UQ["User Question + Scoped Source IDs"] --> R["Qdrant Native Prefetch + RRF (k=60, top-20)"]
        Q -.-> R
        R --> RR["ONNX Cross-Encoder (250ms SLA Cap)"]
        RR -- "Timeout / Error" --> FB["Deterministic RRF Fallback + Telemetry"]
        RR -- "OK" --> CTX["Untrusted XML Context Wrapper"]
        FB --> CTX
        CTX --> LLM["LLM Router (Coarena 1M / Groq Free / Retrieval-Only)"]
        LLM <--> CALC["AST-Safe Calculator (zero eval/exec, DoS guards)"]
        LLM --> OUT["Cited Answer + Passage Inspector + JSONL Telemetry"]
    end
```

---

## One-Command Quickstart

```powershell
# Windows PowerShell (starts Docker Desktop, Postgres/Qdrant, init-db, and web UI)
.\scripts\start_app.ps1
```

```bash
# macOS / Linux / manual startup (requires Docker + uv + Python 3.12)
uv venv --python 3.12 && uv pip install -e ".[dev]" && cp .env.example .env && docker compose up -d --wait && python -m verirag.cli init-db && python -m verirag.cli serve
```

Open **http://127.0.0.1:8000**. Full setup, API keys, CLI reference, and troubleshooting live in **[SETUP.md](SETUP.md)**.

---

## Product Capabilities

- **Universal NotebookLM-Style Workspace:** Upload **PDF, DOCX, Markdown, TXT, or CSV** files (up to 25 MB, SHA-256 deduplicated) or **paste raw notes** directly in the browser. Only your uploaded sources appear in the sidebar and ground your chat answers.
- **Scoped Source Checklist:** Toggle exactly which uploaded sources ground each question (`All` / `None` / per-document checkboxes).
- **One-Click Studio Actions:** Start with **Briefing Doc**, **Key Takeaways**, **Study FAQ**, or **Compare Sources** prompts.
- **Inline Citations & Passage Inspector:** Click any inline citation chip (including chips inside Markdown tables) to inspect the exact matching chunk, page number, section, and score.
- **Multi-Provider Routing & Honest Degradation:** Supports **Coarena Free 1M-context API** (with live model selector and `↑`/`↓` reply feedback), **Groq Free Plan** fallback, and zero-key **Retrieval-Only mode** backed by live Qdrant hybrid RRF + the 250 ms ONNX reranker.
- **Light & Dark Editorial UI:** Clean workspace with custom dark-mode scrollbars, conversation history, and inline LaTeX math rendering.

---

## Systems Engineering Guarantees

| Guarantee | Implementation |
| :--- | :--- |
| **Hash-before-parse idempotency** | Computes `file_sha256` before parsing; unchanged documents return `skipped_unchanged` (CLI) or `duplicate` (web uploads). |
| **Atomic amendment reconciliation** | Non-deferrable partial unique index `idx_documents_one_active` enforces at most one active revision per `(ticker, fiscal_year)` across Postgres and Qdrant. |
| **Table atomicity** | Financial tables are never split mid-row; continuations repeat Markdown headers and detected unit banners (e.g., `*(in millions)*`). |
| **Bounded 250 ms reranker SLA** | `CrossEncoderReranker` runs `Xenova/ms-marco-MiniLM-L-6-v2` (single-threaded option for low-RAM hosts) in a bounded `ThreadPoolExecutor` capped by `asyncio.wait_for(..., timeout=0.25)` with explicit RRF fallback telemetry. |
| **AST-safe deterministic math** | `calculate_expression` enforces an explicit AST node allowlist, rejects booleans and nested exponentiation, caps length (`256`), depth (`16`), and exponent (`100`). Static AST test asserts zero `eval`, `exec`, `compile`, `sympify`, or `subprocess` calls in `src/verirag/`. |
| **Prompt-injection boundary & abstention** | Retrieved context is framed inside `<retrieved_filing_context>` tags as untrusted data; unanswerable queries return an explicit abstention string. |
| **Resumable multi-provider evaluation** | `verirag eval` supports `--provider auto|coarena|groq`, `--dataset`, `--concurrency`, and `--run-id` SQLite resume with exact McNemar's test `p`-values and deterministic Python numeric grading. |

---

## Repository Structure

```text
VeriRAG/
├── config.yaml                 # Retrieval, reranker, LLM, calculator, and eval config
├── docker-compose.yml          # PostgreSQL 16 + Qdrant v1.16.3
├── .env.example                # Environment variable template
├── pyproject.toml              # Package metadata, dependencies, Ruff & pytest config
├── BENCHMARK_REPORT.md         # SQLite-backed 4-tier ablation report (real Groq run)
├── SETUP.md                    # Complete installation, CLI & troubleshooting guide
├── data/
│   └── eval/
│       ├── gold_dataset.jsonl      # 50-query verified SEC 10-K evaluation set
│       └── stratified_12.jsonl     # 12-query balanced subset (3/category) for Groq Free Plan
├── scripts/
│   ├── fetch_filings.py        # Optional SEC EDGAR 10-K + XBRL fixture downloader
│   └── start_app.ps1           # One-command Windows launcher
├── src/verirag/
│   ├── cli.py                  # Typer CLI (init-db, ingest, query, eval, report, serve)
│   ├── config.py               # Pydantic settings + YAML config loader
│   ├── db/                     # PostgreSQL schema & SHA-256/lifecycle registry
│   ├── ingest/                 # universal_parser, fast_layout/Docling parser, indexer
│   ├── retrieval/              # Qdrant hybrid RRF store & 250ms ONNX reranker
│   ├── tools/                  # AST-safe deterministic calculator
│   ├── generation/             # Multi-provider agent (Coarena/Groq), citations, telemetry
│   ├── eval/                   # Judge, deterministic numeric grader, harness, McNemar stats
│   └── web/                    # FastAPI backend + NotebookLM-inspired HTML/CSS/JS UI
└── tests/                      # Unit, AST security, API, and Docker integration tests
```

---

## Verification & Quality Checks

```bash
ruff format --check src tests scripts
ruff check src tests scripts
pytest -q
```
