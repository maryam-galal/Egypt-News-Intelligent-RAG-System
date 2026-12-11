-- Additive schema for automatic YouTube collection and consent-based discovery.
-- All statements are idempotent. No existing table or column is dropped or renamed.

CREATE TABLE IF NOT EXISTS youtube_collection_keywords (
    id BIGSERIAL PRIMARY KEY,
    keyword TEXT NOT NULL,
    normalized_keyword TEXT NOT NULL,
    language TEXT NOT NULL DEFAULT 'ar',
    source TEXT NOT NULL DEFAULT 'predefined',
    weight DOUBLE PRECISION NOT NULL DEFAULT 0.5,
    priority INTEGER NOT NULL DEFAULT 100,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    usage_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TIMESTAMPTZ,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (normalized_keyword, source)
);
CREATE INDEX IF NOT EXISTS idx_youtube_keywords_enabled
    ON youtube_collection_keywords (enabled, priority, weight DESC);
CREATE INDEX IF NOT EXISTS idx_youtube_keywords_source
    ON youtube_collection_keywords (source, enabled);

CREATE TABLE IF NOT EXISTS youtube_discovery_checkpoints (
    keyword_key TEXT PRIMARY KEY,
    last_successful_published_at TIMESTAMPTZ,
    last_run_at TIMESTAMPTZ,
    last_run_id TEXT,
    last_window_start TIMESTAMPTZ,
    last_window_end TIMESTAMPTZ,
    failure_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS youtube_discovery_runs (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    dag_run_id TEXT,
    mode TEXT NOT NULL DEFAULT 'auto',
    window_start TIMESTAMPTZ,
    window_end TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'running',
    keywords_selected INTEGER NOT NULL DEFAULT 0,
    keywords_succeeded INTEGER NOT NULL DEFAULT 0,
    keywords_failed INTEGER NOT NULL DEFAULT 0,
    api_requests INTEGER NOT NULL DEFAULT 0,
    candidates_found INTEGER NOT NULL DEFAULT 0,
    candidates_registered INTEGER NOT NULL DEFAULT 0,
    candidates_skipped INTEGER NOT NULL DEFAULT 0,
    acquisitions_attempted INTEGER NOT NULL DEFAULT 0,
    acquisitions_indexed INTEGER NOT NULL DEFAULT 0,
    acquisitions_reused INTEGER NOT NULL DEFAULT 0,
    acquisitions_failed INTEGER NOT NULL DEFAULT 0,
    errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    stats JSONB NOT NULL DEFAULT '{}'::jsonb,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_youtube_runs_status
    ON youtube_discovery_runs (status, started_at DESC);

CREATE TABLE IF NOT EXISTS youtube_discovery_run_keywords (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL,
    keyword_id BIGINT,
    keyword TEXT NOT NULL,
    normalized_keyword TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'predefined',
    priority INTEGER NOT NULL DEFAULT 100,
    window_start TIMESTAMPTZ,
    window_end TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'selected',
    api_requests INTEGER NOT NULL DEFAULT 0,
    candidates_found INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, normalized_keyword)
);
CREATE INDEX IF NOT EXISTS idx_youtube_run_keywords_run
    ON youtube_discovery_run_keywords (run_id, status);

CREATE TABLE IF NOT EXISTS youtube_discovery_candidates (
    id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL UNIQUE,
    run_id TEXT,
    keyword TEXT,
    query TEXT,
    matched_keywords JSONB NOT NULL DEFAULT '[]'::jsonb,
    title TEXT,
    description TEXT,
    channel_id TEXT,
    channel_title TEXT,
    published_at TIMESTAMPTZ,
    video_url TEXT,
    duration_seconds INTEGER,
    discovery_source TEXT NOT NULL DEFAULT 'youtube_data_api',
    relevance_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    raw JSONB NOT NULL DEFAULT '{}'::jsonb,
    status TEXT NOT NULL DEFAULT 'registered',
    status_reason TEXT,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_youtube_candidates_status
    ON youtube_discovery_candidates (status, published_at DESC);
CREATE INDEX IF NOT EXISTS idx_youtube_candidates_run
    ON youtube_discovery_candidates (run_id, status);
CREATE INDEX IF NOT EXISTS idx_youtube_candidates_relevance
    ON youtube_discovery_candidates (relevance_score DESC, published_at DESC);

CREATE TABLE IF NOT EXISTS rag_discovery_approvals (
    id BIGSERIAL PRIMARY KEY,
    token_hash TEXT NOT NULL UNIQUE,
    request_id UUID,
    conversation_id UUID,
    question TEXT NOT NULL,
    governorate TEXT,
    category TEXT,
    days INTEGER,
    top_k INTEGER NOT NULL DEFAULT 5,
    source_types TEXT[],
    history JSONB,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    decided_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    response JSONB,
    error TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_rag_approvals_status
    ON rag_discovery_approvals (status, expires_at);
ALTER TABLE rag_discovery_approvals
    ADD COLUMN IF NOT EXISTS date_window JSONB;
CREATE UNIQUE INDEX IF NOT EXISTS uq_rag_approvals_pending_request
    ON rag_discovery_approvals (request_id)
    WHERE status = 'pending' AND request_id IS NOT NULL;
