# VeriRAG

**VeriRAG** is a verifiable, production-grade Retrieval-Augmented Generation (RAG) system engineered for dense, multi-table enterprise documents. It is benchmarked on FY2024–FY2025 SEC Form `10-K` (and `10-K/A` amendment) filings for Alphabet (`GOOGL`), Meta Platforms (`META`), NVIDIA (`NVDA`), Microsoft (`MSFT`), and PayPal (`PYPL`).

## Architecture Overview

```text
[SEC 10-K / 10-K/A PDFs]
          │
          ▼
   SHA-256 Gatekeeper (PostgreSQL 16) ── unchanged hash ──► Skip & Log
          │ new / amended filing
          ▼
   IBM Docling Parser (header-aware prose + atomic Markdown tables w/ unit banners)
          │
          ▼
   Qdrant Hybrid Index (BAAI/bge-small-en-v1.5 384d dense + Qdrant/bm25 sparse)
          │ is_active=true lifecycle (atomic 10-K/A reconciliation)
          ▼
   Query ──► Qdrant Native Prefetch + RRF (k=60, top-20)
                │
                ▼
          ONNX Cross-Encoder Reranker (bounded ThreadPoolExecutor, 250ms timeout)
                │ Timeout / Error ──► silent fallback to RRF order
                ▼
          Groq Generator (openai/gpt-oss-120b, reasoning_format="hidden")
                │ ◄──► AST-Safe Calculator Tool (zero eval/exec, DoS guards)
                ▼
          Grounded Answer + [TICKER | FYXXXX | Section | p.XX] + JSONL Telemetry
```

## Key Engineering Guarantees

- **Hash-Before-Parse Idempotency:** Computes `file_sha256` before invoking IBM Docling; unchanged filings return `skipped_unchanged`.
- **Atomic `10-K/A` Reconciliation:** Non-deferrable partial unique index `idx_documents_one_active` enforces at most one active revision per `(ticker, fiscal_year)` across PostgreSQL and Qdrant.
- **Table Atomicity:** Financial tables are never split mid-row. Continuation chunks repeat the Markdown header row and detected unit banner (e.g., `*(in millions)*`).
- **Bounded 250ms Reranker SLA:** `CrossEncoderReranker` executes `Xenova/ms-marco-MiniLM-L-6-v2` (FastEmbed ONNX mirror of `cross-encoder/ms-marco-MiniLM-L-6-v2`) inside a bounded `ThreadPoolExecutor` wrapped in `asyncio.wait_for(..., timeout=0.25)` with deterministic RRF fallback telemetry.
- **AST-Safe Deterministic Math:** `calculate_expression` enforces an explicit AST allowlist, rejects `bool` literals and nested exponentiation, caps length (`256`), AST depth (`16`), and exponent magnitude (`100`), and has zero `eval()`, `exec()`, `compile()`, `sympify()`, or `subprocess` usage anywhere in `src/verirag/`.
- **Prompt Injection Defense & Abstention:** Retrieved context is wrapped inside `<retrieved_filing_context>` tags as untrusted reference data. Unanswerable queries return the exact abstention string.
- **Zero-Mock Evaluation:** All `BENCHMARK_REPORT.md` figures must originate from real Groq API runs persisted to `results/eval_runs.sqlite`.

## Prerequisites

- Python `>= 3.11` (recommended: `3.12` via [`uv`](https://docs.astral.sh/uv/))
- Docker Desktop (for `postgres:16-alpine` and `qdrant/qdrant:v1.16.3`)
- A Groq API key for live `query` and `eval` runs (`GROQ_API_KEY` in `.env`)

## Quickstart

### 1. Environment Setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
cp .env.example .env
# Edit .env and set GROQ_API_KEY=gsk_...
```

### 2. Start PostgreSQL 16 & Qdrant

```bash
docker compose up -d --wait
verirag init-db
```

### 3. Download SEC EDGAR 10-K Corpus

Downloads official public FY2024–FY2025 filings for `GOOGL`, `META`, `NVDA`, `MSFT`, and `PYPL` directly from SEC EDGAR into gitignored `data/raw_pdfs/`, builds Item 8 XBRL GAAP summary tables, and optionally creates a deterministic `10-K/A` amendment fixture:

```bash
python scripts/fetch_filings.py --with-amendment-fixture --dump-facts results/xbrl_facts.json
```

### 4. Ingest & Query

```bash
verirag ingest --path data/raw_pdfs
verirag query "What was NVDA's YoY revenue growth from FY2024 to FY2025?" --tier tier4_full
```

### 5. Universal NotebookLM-Style Chat UI

On Windows, use the one-command launcher (starts Docker Desktop if stopped, runs `init-db`, and launches the clean universal web workspace with zero hardcoded documents):

```powershell
.\scripts\start_app.ps1
```

Or launch manually:

```bash
docker desktop start        # Windows only, if daemon is stopped
docker compose up -d --wait
python -m verirag.cli init-db
python -m verirag.cli serve
# Open http://127.0.0.1:8000
```

Features:
- **Pure Universal Workspace:** Only the documents you upload or paste appear in the sidebar and ground your chat answers (SEC 10-K benchmark filings remain isolated to the CLI/eval pipeline).
- **Universal Document Uploads:** Click **`+ Add source`** in the sidebar to upload **PDF, DOCX, Markdown, TXT, or CSV** files (up to 25 MB, SHA-256 deduplicated) or **paste text/notes** directly.
- **NotebookLM Source Checklist:** Check/uncheck exactly which uploaded documents ground each answer.
- **Studio Prompts:** One-click **Briefing Doc**, **Key Takeaways**, **Study FAQ**, and **Compare Sources** starters.
- **Coarena Free 1M-Context API (Primary) + Groq Fallback:** Add `COARENA_API_KEY` (OpenAI-compatible `https://coarena.ai/api/v1`, e.g. `gpt-6-2-sol` with 1M context window) in `.env` for synthesized answers, wider `top_k=12` retrieval recall, model switching, and thumbs up/down feedback (`POST /api/v1/feedback`). Without a key, the UI still works in real **Retrieval-Only mode** (live Qdrant hybrid RRF + 250ms ONNX reranker + clickable citations and source passages).

## 4-Tier Unconfounded Ablation Matrix

Only one independent variable changes per tier:

| Tier | Config ID | Retrieval | Reranker | Calculator Tool | Variable Isolated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Tier 1 | `tier1_dense_only` | Dense (`bge-small`) | Disabled | Disabled | Raw baseline |
| Tier 2 | `tier2_dense_calc` | Dense (`bge-small`) | Disabled | Enabled | AST Calculator lift |
| Tier 3 | `tier3_hybrid_calc` | Dense + BM25 (RRF `k=60`) | Disabled | Enabled | Hybrid RRF lift |
| Tier 4 | `tier4_full` | Dense + BM25 (RRF `k=60`) | Cross-Encoder (250ms cap) | Enabled | Reranker + fallback lift |

Run the real 50-query gold dataset (`data/eval/gold_dataset.jsonl`) and render `BENCHMARK_REPORT.md` (with pairwise McNemar's test `p`-values, latency percentiles, category breakdown, and failure taxonomy):

```bash
verirag eval --all-tiers
verirag report --output BENCHMARK_REPORT.md
```

Runs are resumable via `--run-id <id>`.

## Verification & Quality Checks

```bash
ruff format --check src tests scripts
ruff check src tests scripts
pytest -q
```

All unit tests (calculator DoS/no-eval audit, parser chunking, hash-before-parse short-circuit, reranker 250ms fallback, 4-tier agent isolation, deterministic numeric grading, McNemar's test, SQLite resume, CLI E2E) and live Docker integration tests (Postgres `SHA-256` skip, atomic `10-K/A` flip, Qdrant active-only dense & RRF `k=60` search) run via `pytest -q`.
