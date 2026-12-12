# VeriRAG

**A verifiable, universal NotebookLM-style document research workspace and hybrid RAG engine.**

VeriRAG turns dense PDFs, DOCX files, Markdown notes, CSVs, and pasted text into a citation-backed Q&A workspace. Every answer is grounded in explicit source passages, guarded by a bounded-latency ONNX reranker and an AST-safe calculator tool, and evaluated with an unconfounded 4-tier ablation harness.

> Looking for installation, API keys, Docker commands, and troubleshooting? Jump to **[SETUP.md](SETUP.md)**.

---

## Why VeriRAG Exists (5 Production RAG Failure Modes Solved)

Most demo RAG apps break the moment documents get long, tabular, or quantitative. VeriRAG is engineered around five specific production failure modes:

| Failure Mode | Typical Failure | VeriRAG Solution |
| :--- | :--- | :--- |
| **Table destruction** | Fixed-size chunkers split tables mid-row, separating headers, units, and numbers | Atomic Markdown table chunking that repeats headers and unit banners (e.g., `*(in millions)*`) on continuations |
| **Duplicate / stale indexing** | Re-running ingestion re-parses unchanged PDFs or serves superseded revisions | PostgreSQL SHA-256 gatekeeper (hash-before-parse skip) + atomic `is_active` lifecycle flip across Postgres and Qdrant |
| **Lexical vs. semantic mismatch** | Dense embeddings miss exact codes, model IDs, line items, and acronyms | Hybrid Qdrant retrieval combining `BAAI/bge-small-en-v1.5` (384d dense) + `Qdrant/bm25` sparse vectors via native RRF (`k=60`) |
| **Unbounded reranker tail latency** | CPU cross-encoders stall request threads under load | Thread-offloaded ONNX `ms-marco-MiniLM-L-6-v2` with a hard **250 ms** `asyncio.wait_for` cap and deterministic RRF fallback |
| **LLM mental-math hallucinations** | Models approximate YoY growth, margins, and deltas in prose | Explicit AST-safe Python calculator tool with strict allowlist, DoS guards, and zero `eval`/`exec` primitives |

---

## Architecture

```text
  [PDF / DOCX / MD / TXT / CSV / Pasted Text]
                       │
                       ▼
        SHA-256 Gatekeeper (PostgreSQL 16) ── unchanged hash ──► Skip & Return Duplicate
                       │ new / amended document
                       ▼
        Layout-Aware Parser (fast_layout default / Docling option)
          • Header-aware prose windows (512 tok, 64 tok overlap)
          • Atomic Markdown tables (repeated headers + unit banners)
                       │
                       ▼
        Qdrant Hybrid Index (is_active=true enforced on every query)
          • Dense:  BAAI/bge-small-en-v1.5 (384-dim cosine)
          • Sparse: Qdrant/bm25 (IDF)
                       │
                       ▼
   Query ──► Qdrant Native Prefetch + RRF (k=60, top-20)
                       │
                       ▼
             ONNX Cross-Encoder Reranker (Xenova/ms-marco-MiniLM-L-6-v2)
               • Bounded ThreadPoolExecutor(max_workers=2), 250ms timeout
               • Timeout / error ──► fallback to RRF order + telemetry flag
                       │
                       ▼
             LLM Provider Routing (strict <retrieved_filing_context> framing)
               • Primary:  Coarena Free API (OpenAI-compatible, 1M context, top_k=12)
               • Fallback: Groq Free Plan (openai/gpt-oss-120b, 8k TPM)
               • No key:   Honest Retrieval-Only mode (ranked passages + citations)
                       │ ◄──► AST-Safe Calculator Tool (zero eval/exec, DoS caps)
                       ▼
     Grounded Answer + Clickable Inline Citations + Source Passages + JSONL Telemetry
```

---

## Product Capabilities

- **Universal NotebookLM-Style Workspace:** Upload **PDF, DOCX, Markdown, TXT, or CSV** files (up to 25 MB, SHA-256 deduplicated) or **paste raw notes** directly in the browser. Only your uploaded sources appear in the sidebar and ground your chat responses.
- **Scoped Source Checklist:** Toggle exactly which uploaded sources are active for any question (`All` / `None` / per-document checkboxes).
- **One-Click Studio Actions:** Start instantly with **Briefing Doc**, **Key Takeaways**, **Study FAQ**, or **Compare Sources** prompts.
- **Inline Citations & Passage Inspector:** Click any inline citation chip (including chips rendered inside Markdown tables) to open the exact matching chunk, page number, section, and similarity score in the Source Passages drawer.
- **Flexible LLM Support & Honest Degradation:** Use **Coarena's Free 1M-context API** (with live model selector and `↑`/`↓` reply feedback via `POST /api/v1/feedback`), fall back to **Groq Free Plan**, or run with zero API keys in **Retrieval-Only mode** backed by live Qdrant hybrid RRF and the 250 ms reranker.
- **Light & Dark Editorial UI:** Clean, distraction-free interface with custom dark-mode scrollbars, conversation history management, and inline LaTeX math rendering.

---

## Systems Engineering Guarantees

| Guarantee | Implementation |
| :--- | :--- |
| **Hash-before-parse idempotency** | Computes `file_sha256` before invoking the parser; unchanged documents short-circuit as `skipped_unchanged` (CLI) or `duplicate` (web uploads). |
| **Atomic amendment reconciliation** | Non-deferrable partial unique index `idx_documents_one_active` guarantees at most one active revision per `(ticker, fiscal_year)` across PostgreSQL and Qdrant. |
| **Bounded reranker SLA** | `CrossEncoderReranker` isolates ONNX inference in a bounded `ThreadPoolExecutor` wrapped in `asyncio.wait_for(..., timeout=0.25)`, recording `rerank_status` and `rerank_fallback_used` on every request. |
| **AST-safe deterministic math** | `calculate_expression` enforces an explicit AST node allowlist, rejects booleans and nested exponentiation, caps length (`256`), depth (`16`), and exponent (`100`). Verified by a static AST test asserting zero `eval`, `exec`, `compile`, `sympify`, or `subprocess` calls in `src/verirag/`. |
| **Prompt-injection boundary & abstention** | Retrieved passages are wrapped in `<retrieved_filing_context>` tags as untrusted reference data. Unanswerable questions return an explicit abstention message instead of hallucinating. |
| **Unconfounded 4-tier evaluation** | Each tier changes exactly one independent variable, persisted to resumable SQLite with exact McNemar's test `p`-values and deterministic Python numeric grading. |

---

## Quickstart

Full setup details, environment variables, and troubleshooting live in **[SETUP.md](SETUP.md)**.

```bash
# 1. Install dependencies & configure .env
uv venv --python 3.12 && uv pip install -e ".[dev]" && cp .env.example .env

# 2. Start PostgreSQL 16 + Qdrant and initialize schema/indexes
docker compose up -d --wait && python -m verirag.cli init-db

# 3. Launch the VeriRAG web workspace at http://127.0.0.1:8000
python -m verirag.cli serve
```

On Windows PowerShell, `.\scripts\start_app.ps1` starts Docker Desktop if needed, brings up Postgres and Qdrant, runs `init-db`, and launches the server in one command.

---

## Evaluation & Ablation Harness

The CLI also ships an isolated benchmarking pipeline (`scripts/fetch_filings.py` + `data/eval/gold_dataset.jsonl`) grounded in FY2024–FY2025 SEC Form `10-K` filings (`GOOGL`, `META`, `NVDA`, `MSFT`, `PYPL`). Benchmark filings never pollute the universal web workspace (`GET /api/sources` returns user uploads only).

| Tier | Config ID | Retrieval | Reranker | Calculator | Variable Isolated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Tier 1 | `tier1_dense_only` | Dense (`bge-small`) | Off | Off | Raw baseline |
| Tier 2 | `tier2_dense_calc` | Dense (`bge-small`) | Off | On | AST calculator lift |
| Tier 3 | `tier3_hybrid_calc` | Dense + BM25 (RRF `k=60`) | Off | On | Hybrid RRF lift |
| Tier 4 | `tier4_full` | Dense + BM25 (RRF `k=60`) | ONNX (250 ms cap) | On | Reranker + fallback lift |

```bash
python -m verirag.cli eval --all-tiers
python -m verirag.cli report --output BENCHMARK_REPORT.md
```

*Zero-mock policy:* No fabricated scores are checked into this repo. `BENCHMARK_REPORT.md` is generated solely from live evaluation runs persisted in `results/eval_runs.sqlite`.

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
│   └── eval/gold_dataset.jsonl # 50-query verified SEC 10-K evaluation set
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

Test coverage includes AST calculator DoS and banned-primitive static audits, universal multi-format parsing, layout-aware table chunking, hash-before-parse short-circuiting, 250 ms reranker timeout fallback, FastAPI upload/source-scoping/feedback tests, deterministic numeric grading, McNemar's test, SQLite resume, and live Docker Postgres/Qdrant integration tests.
