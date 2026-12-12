# VeriRAG Setup Guide

Complete installation, configuration, CLI reference, and troubleshooting guide for running **VeriRAG** locally on Windows, macOS, or Linux.

---

## 1. Prerequisites

- **Python `>= 3.11`** (recommended: `3.12` via [`uv`](https://docs.astral.sh/uv/))
- **Docker Desktop** (for `postgres:16-alpine` and `qdrant/qdrant:v1.16.3`)
- **API keys (optional for UI, required for live LLM answers & `eval`):**
  - **Primary (recommended):** `COARENA_API_KEY` — OpenAI-compatible Free Model API (`https://coarena.ai/api/v1`) with 1M-token context window.
  - **Fallback / Eval:** `GROQ_API_KEY` — Groq Cloud Free Plan (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`).
  - **No API key:** The web workspace still runs in **Retrieval-Only mode** using live Qdrant hybrid RRF + the 250 ms ONNX reranker.

---

## 2. Clone & Install Dependencies

### Windows (PowerShell)

```powershell
git clone https://github.com/GKSHRIRAM/VeriRAG.git
cd VeriRAG

uv venv --python 3.12
uv pip install -e ".[dev]"
Copy-Item .env.example .env
```

### macOS / Linux

```bash
git clone https://github.com/GKSHRIRAM/VeriRAG.git
cd VeriRAG

uv venv --python 3.12
uv pip install -e ".[dev]"
cp .env.example .env
```

---

## 3. Configure `.env`

Open `.env` and fill in your API key(s). Never commit `.env` (it is already ignored in `.gitignore`).

```dotenv
# Primary: Coarena Free Model API (1M context window, OpenAI-compatible)
COARENA_API_KEY=your_coarena_api_key
COARENA_BASE_URL=https://coarena.ai/api/v1

# Optional fallback / CLI evaluation: Groq Cloud Free Plan (8k TPM)
GROQ_API_KEY=gsk_your_groq_api_key

# Local Docker services (matches docker-compose.yml defaults)
POSTGRES_DSN=postgresql://verirag:verirag@localhost:5432/verirag
QDRANT_URL=http://localhost:6333
VERIRAG_LOG_LEVEL=INFO
```

Model selection, retrieval parameters, chunk sizes, reranker SLA, and calculator caps live in [`config.yaml`](config.yaml).

### Key `config.yaml` Settings

| Section | Key | Default | Notes |
| :--- | :--- | :--- | :--- |
| `chunking` | `parser_backend` | `"fast_layout"` | Low-RAM `pypdf` layout parser. Switch to `"docling"` if you have >= 24 GB RAM / GPU. |
| `qdrant` | `rrf_k` / `final_top_k` | `60` / `6` | Coarena auto-expands `top_k` to `12` to leverage its 1M context window. |
| `reranker` | `timeout_ms` | `250` | Hard SLA cap on `Xenova/ms-marco-MiniLM-L-6-v2` before falling back to RRF order. |
| `llm` | `provider` / `model` | `"auto"` / `"gpt-6-2-sol"` | `"auto"` prefers Coarena, falls back to Groq, then Retrieval-Only mode. |
| `groq` | `generator.model` | `"openai/gpt-oss-120b"` | Free Plan default (`$0.00` cost config). Judge uses `qwen/qwen3.8-27b`. |

---

## 4. Start Services & Launch the Web App

### Option A: One-Command Launcher (Windows)

Starts Docker Desktop (if stopped), brings up PostgreSQL 16 + Qdrant, applies schema/indexes, and opens the workspace on `http://127.0.0.1:8000`:

```powershell
.\scripts\start_app.ps1
```

### Option B: Manual Startup (All Platforms)

```bash
# Ensure Docker Desktop is running (Windows CLI shortcut: docker desktop start)
docker compose up -d --wait

# Apply PostgreSQL schema (documents + user_sources) and verify Qdrant collection/indexes
.venv/Scripts/python.exe -m verirag.cli init-db   # macOS/Linux: .venv/bin/python -m verirag.cli init-db

# Launch the universal NotebookLM-style workspace
.venv/Scripts/python.exe -m verirag.cli serve     # macOS/Linux: .venv/bin/python -m verirag.cli serve
```

Open **http://127.0.0.1:8000** in your browser and click **`+ Add source`** to upload a PDF, DOCX, Markdown, TXT, or CSV file (up to 25 MB) or paste text/notes.

---

## 5. CLI Reference

All commands work via `verirag <command>` or `python -m verirag.cli <command>` (prefer `python -m verirag.cli` on Windows if `verirag.exe` is locked by a running server).

| Command | Purpose | Common Flags |
| :--- | :--- | :--- |
| `init-db` | Apply PostgreSQL DDL and verify Qdrant hybrid collection + payload indexes | `--config config.yaml` |
| `serve` | Start FastAPI web UI & API server | `--host 127.0.0.1`, `--port 8000`, `--no-warmup`, `--reload` |
| `ingest` | Hash-check, parse, and index PDF filings into Postgres + Qdrant | `--path data/raw_pdfs`, `--parser fast_layout\|docling` |
| `query` | Run a single grounded CLI query with telemetry and citations | `--tier tier4_full`, `--ticker`, `--fiscal-year`, `--sector`, `--section` |
| `eval` | Run the unconfounded 4-tier ablation harness to SQLite | `--all-tiers`, `--tier <id>`, `--run-id <id>`, `--limit <n>` |
| `report` | Render `BENCHMARK_REPORT.md` with McNemar's test and latency stats | `--output BENCHMARK_REPORT.md` |

---

## 6. Optional: SEC EDGAR Benchmark Pipeline

This pipeline is completely isolated from the universal web workspace. Only use it if you want to reproduce the 4-tier SEC Form `10-K` / `10-K/A` ablation benchmark:

```bash
# Download official FY2024–FY2025 10-K filings for GOOGL, META, NVDA, MSFT, PYPL
# plus XBRL summary tables and a synthetic 10-K/A amendment fixture (stored in gitignored dirs)
python scripts/fetch_filings.py --with-amendment-fixture --dump-facts results/xbrl_facts.json

# Ingest corpus (second run skips all unchanged filings via SHA-256 gatekeeper)
python -m verirag.cli ingest --path data/raw_pdfs

# Single CLI query
python -m verirag.cli query "What was NVDA's YoY revenue growth from FY2024 to FY2025?" --tier tier4_full

# Run the 50-query gold dataset (requires GROQ_API_KEY) and generate report
python -m verirag.cli eval --all-tiers
python -m verirag.cli report --output BENCHMARK_REPORT.md
```

---

## 7. Verification, Linting & Testing

```bash
# Code formatting & linting
ruff format --check src tests scripts
ruff check src tests scripts

# Run unit + integration tests (Docker services must be up for DB/Qdrant tests)
pytest -q
```

If you are running on a 16 GB RAM machine while Docker Desktop and the web server are already resident, run targeted unit suites to avoid memory pressure:

```bash
pytest tests/test_web_api.py tests/test_agent.py tests/test_config.py tests/test_calculator.py tests/test_universal_parser.py
```

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified` | Docker Desktop daemon is not running on Windows | Run `docker desktop start` (or open Docker Desktop), wait until ready, then re-run `docker compose up -d --wait`. |
| `Connection refused` on port `5432` or `6333` | Postgres or Qdrant container is stopped or not healthy | Check `docker compose ps` and run `docker compose up -d --wait`. |
| `os error 32` when running `uv pip install -e .` on Windows | `verirag.exe` is locked by a running `verirag serve` process | Stop the running server (`Ctrl+C`), re-run `uv pip install -e ".[dev]"`, or launch via `.venv\Scripts\python.exe -m verirag.cli serve`. |
| Port `8000` already in use or UI shows stale data | An older VeriRAG server process is still listening on `8000` | Find and stop the old PID (`netstat -ano \| findstr :8000` then `Stop-Process -Id <PID> -Force`), or pass `--port 8001`. |
| UI answers show *"Retrieval-Only mode"* | Neither `COARENA_API_KEY` nor `GROQ_API_KEY` is configured in `.env` | Add a valid key to `.env` and restart the server. |
| `docling` hangs or OOMs on CPU (16 GB RAM) | PyTorch layout model (`docling-layout-heron`) exceeds local CPU/RAM budget | Keep default `parser_backend: "fast_layout"` in `config.yaml` (or pass `--parser fast_layout`). |
| `huggingface_hub` symlink warning on Windows | Windows Developer Mode is disabled | Harmless — FastEmbed downloads and caches ONNX models normally without symlinks. |
| `429 Too Many Requests` on Groq Free Plan | Free tier RPM/TPM cap hit during `eval` | Wait for reset or resume the saved SQLite run with `--run-id <id>`. Increase `min_delay_seconds` in `config.yaml` if needed. |
