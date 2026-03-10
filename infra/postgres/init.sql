-- ArXiv RAG Pipeline — PostgreSQL Schema
-- Single database, clean schema

-- ── Papers registry ────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id        VARCHAR(50) PRIMARY KEY,
    title           TEXT,
    authors         TEXT[],
    abstract        TEXT,
    categories      TEXT[],
    published_date  DATE,
    pdf_url         TEXT,
    has_full_pdf    BOOLEAN DEFAULT FALSE,
    chunk_count     INTEGER DEFAULT 0,
    key_techniques  TEXT[],
    ingested_at     TIMESTAMP DEFAULT NOW()
);

-- ── Ingestion run log ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS ingestion_runs (
    id              SERIAL PRIMARY KEY,
    run_date        DATE NOT NULL UNIQUE,
    papers_fetched  INTEGER DEFAULT 0,
    pdfs_parsed     INTEGER DEFAULT 0,
    chunks_indexed  INTEGER DEFAULT 0,
    eval_scores     JSONB,          -- daily retrieval quality check
    status          VARCHAR(20) DEFAULT 'running',
    started_at      TIMESTAMP DEFAULT NOW(),
    completed_at    TIMESTAMP
);

-- ── Daily digest ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS daily_digests (
    id              SERIAL PRIMARY KEY,
    digest_date     DATE NOT NULL UNIQUE,
    content         TEXT,
    paper_count     INTEGER,
    top_topics      TEXT[],
    top_techniques  TEXT[],
    created_at      TIMESTAMP DEFAULT NOW()
);

-- ── Chat history ───────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at  TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id              SERIAL PRIMARY KEY,
    session_id      UUID REFERENCES chat_sessions(session_id),
    role            VARCHAR(20),        -- user | assistant
    content         TEXT,
    sources         JSONB,              -- cited chunks
    react_trace     JSONB,              -- step-by-step tool calls
    judge_scores    JSONB,              -- faithfulness/relevance/actionability
    user_level      VARCHAR(20),        -- beginner|intermediate|advanced
    created_at      TIMESTAMP DEFAULT NOW()
);

-- ── Indexes ────────────────────────────────────────────────────
CREATE INDEX IF NOT EXISTS idx_papers_date
    ON papers(published_date DESC);
CREATE INDEX IF NOT EXISTS idx_chat_session
    ON chat_messages(session_id);
CREATE INDEX IF NOT EXISTS idx_runs_date
    ON ingestion_runs(run_date DESC);
CREATE INDEX IF NOT EXISTS idx_chat_created
    ON chat_messages(created_at DESC);
