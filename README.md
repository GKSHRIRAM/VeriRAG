# VeriRAG

Eliminates table-splitting hallucinations, mental-math errors, stale document revisions, and unbounded reranker latency across dense multi-table PDFs and universal user documents.
Delivers a NotebookLM-style research workspace with clickable inline citations, deterministic AST math, hybrid Qdrant retrieval, and an unconfounded 4-tier ablation harness.

---

## 4-Tier Unconfounded Ablation Matrix & Benchmark Status

> **Zero-mock policy:** No placeholder or fabricated numbers are committed to this repository. `BENCHMARK_REPORT.md` is rendered exclusively from live LLM runs persisted to `results/eval_runs.sqlite` (`src/verirag/eval/stats.py`). Run the command below against your API key to generate it locally.

| Tier | Config ID | Retrieval | Reranker | Calculator Tool | Variable Isolated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Tier 1 | `tier1_dense_only` | Dense (`bge-small-en-v1.5`) | Off | Off | Raw baseline |
| Tier 2 | `tier2_dense_calc` | Dense (`bge-small-en-v1.5`) | Off | On | AST calculator lift |
| Tier 3 | `tier3_hybrid_calc` | Dense + BM25 (RRF `k=60`) | Off | On | Hybrid RRF lift |
| Tier 4 | `tier4_full` | Dense + BM25 (RRF `k=60`) | ONNX (250 ms cap) | On | Reranker + fallback lift |

*Benchmark corpus ready:* `data/eval/gold_dataset.jsonl` (`n=50` real FY2024–FY2025 SEC Form `10-K` queries: 15 single-hop, 15 multi-step arithmetic, 10 cross-company, 10 unanswerable) plus `data/eval/stratified_12.jsonl` (`n=12`, 3 per category for Groq Free Plan `100 RPD` limits).

```bash
# Full 50-query ablation (Coarena 1M-context API or paid tier)
python -m verirag.cli eval --all-tiers --provider auto
python -m verirag.cli report --output BENCHMARK_REPORT.md

# Free-tier 12-query stratified run (Groq Free Plan, $0.00)
python -m verirag.cli eval --provider groq --dataset data/eval/stratified_12.jsonl --all-tiers
python -m verirag.cli report --output BENCHMARK_REPORT.md
```

*Last live audit status:* Docker (`postgres:16-alpine` + `qdrant/qdrant:v1.16.3`) healthy with 10 SEC 10-K filings indexed (`2,877` chunks); **93/93 pytest tests passing** (unit + live Docker integration). Live LLM benchmark execution is pending host RAM headroom (OpenBLAS/ONNX requires ~2 GB free commit memory alongside WSL2/Docker; CoArena API was in maintenance mode `503` during the audit).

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
