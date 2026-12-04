CREATE TABLE IF NOT EXISTS documents (
    doc_id          UUID PRIMARY KEY,
    ticker          VARCHAR(10) NOT NULL,
    cik             VARCHAR(10) NOT NULL,
    sector          VARCHAR(20) NOT NULL CHECK (sector IN ('Big-Tech', 'FinTech')),
    filing_type     VARCHAR(10) NOT NULL CHECK (filing_type IN ('10-K', '10-K/A')),
    fiscal_year     INT NOT NULL,
    file_sha256     CHAR(64) NOT NULL,
    status          VARCHAR(20) NOT NULL CHECK (status IN ('PENDING', 'INDEXED', 'FAILED')),
    is_active       BOOLEAN NOT NULL DEFAULT FALSE,
    chunk_count     INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    superseded_at   TIMESTAMPTZ NULL,
    UNIQUE (ticker, fiscal_year, file_sha256)
);

-- Enforce at most one active filing per (ticker, fiscal_year)
CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_one_active
    ON documents (ticker, fiscal_year)
    WHERE is_active = TRUE;

CREATE TABLE IF NOT EXISTS document_chunks (
    chunk_id        UUID PRIMARY KEY,
    doc_id          UUID NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    section         VARCHAR(64) NOT NULL,
    page_num        INT NOT NULL,
    chunk_type      VARCHAR(16) NOT NULL CHECK (chunk_type IN ('prose', 'table')),
    token_count     INT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Universal user-uploaded NotebookLM-style sources (PDF, DOCX, MD, TXT, CSV, pasted text)
CREATE TABLE IF NOT EXISTS user_sources (
    source_id       UUID PRIMARY KEY,
    title           TEXT NOT NULL,
    filename        TEXT NOT NULL,
    source_type     VARCHAR(20) NOT NULL,
    file_sha256     CHAR(64) NOT NULL UNIQUE,
    page_count      INT NOT NULL DEFAULT 1,
    chunk_count     INT NOT NULL DEFAULT 0,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
