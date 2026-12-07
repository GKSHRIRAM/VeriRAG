$ErrorActionPreference = "Stop"

Write-Host "==> Checking Docker daemon..." -ForegroundColor Cyan
docker info --format "{{.ServerVersion}}" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "==> Starting Docker Desktop..." -ForegroundColor Cyan
    docker desktop start
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "==> Starting PostgreSQL 16 and Qdrant..." -ForegroundColor Cyan
docker compose up -d --wait
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "==> Initializing database schema and Qdrant indexes..." -ForegroundColor Cyan
.venv\Scripts\python.exe -m verirag.cli init-db
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "==> Launching VeriRAG Universal Document Notebook at http://127.0.0.1:8000 ..." -ForegroundColor Green
.venv\Scripts\python.exe -m verirag.cli serve
