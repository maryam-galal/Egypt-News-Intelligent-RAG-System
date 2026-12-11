-- Add shared source identity and provenance records without replacing Gold tables.
-- This migration preserves analyzed_articles.summary_generated and all existing
-- article/event/issue/cluster relationships. Do not run against production until
-- it has been rehearsed against a disposable restore of the approved backup.

BEGIN;

CREATE TABLE IF NOT EXISTS public.content_sources (
    id BIGSERIAL PRIMARY KEY,
    source_type TEXT NOT NULL CHECK (source_type IN ('newspaper', 'youtube')),
    source_key TEXT NOT NULL,
    display_name TEXT NOT NULL,
    terms_url TEXT,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source_type, source_key),
    UNIQUE (id, source_type)
);

CREATE TABLE IF NOT EXISTS public.source_documents (
    id BIGSERIAL PRIMARY KEY,
    content_source_id BIGINT NOT NULL,
    source_type TEXT NOT NULL CHECK (source_type IN ('newspaper', 'youtube')),
    source_item_id TEXT NOT NULL,
    original_url TEXT NOT NULL,
    title TEXT NOT NULL,
    published_at TIMESTAMPTZ,
    language TEXT,
    processing_status TEXT NOT NULL DEFAULT 'discovered',
    metadata_refreshed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT source_documents_content_source_type_fkey
        FOREIGN KEY (content_source_id, source_type)
        REFERENCES public.content_sources (id, source_type),
    CONSTRAINT source_documents_type_item_key
        UNIQUE (source_type, source_item_id)
);

CREATE INDEX IF NOT EXISTS idx_source_documents_published_at
    ON public.source_documents (published_at DESC);

CREATE INDEX IF NOT EXISTS idx_source_documents_processing_status
    ON public.source_documents (processing_status, updated_at);

CREATE TABLE IF NOT EXISTS public.document_permissions (
    id BIGSERIAL PRIMARY KEY,
    source_document_id BIGINT NOT NULL
        REFERENCES public.source_documents(id) ON DELETE CASCADE,
    authorization_status TEXT NOT NULL DEFAULT 'unknown'
        CHECK (authorization_status IN ('unknown', 'pending', 'authorized', 'restricted', 'revoked', 'expired')),
    grant_reference TEXT,
    granted_by TEXT,
    allowed_operations JSONB NOT NULL DEFAULT '[]'::jsonb,
    policy_reference TEXT,
    reviewed_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_document_permissions_document_status
    ON public.document_permissions (source_document_id, authorization_status);

CREATE TABLE IF NOT EXISTS public.ingestion_runs (
    id BIGSERIAL PRIMARY KEY,
    run_key TEXT NOT NULL,
    content_source_id BIGINT REFERENCES public.content_sources(id) ON DELETE SET NULL,
    discovery_method TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    discovered_count INTEGER NOT NULL DEFAULT 0,
    processed_count INTEGER NOT NULL DEFAULT 0,
    error_count INTEGER NOT NULL DEFAULT 0,
    error_summary TEXT,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_started_at
    ON public.ingestion_runs (started_at DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_source_status
    ON public.ingestion_runs (content_source_id, status);

-- Backfill a shared identity for every existing article. The canonical article
-- URL remains its original key; no article text or summary is copied here.
INSERT INTO public.content_sources (source_type, source_key, display_name)
SELECT 'newspaper', LOWER(BTRIM(source_name)), MIN(BTRIM(source_name))
FROM public.analyzed_articles
GROUP BY LOWER(BTRIM(source_name))
ON CONFLICT (source_type, source_key) DO NOTHING;

INSERT INTO public.source_documents (
    content_source_id,
    source_type,
    source_item_id,
    original_url,
    title,
    published_at,
    processing_status
)
SELECT
    cs.id,
    'newspaper',
    aa.canonical_url,
    aa.canonical_url,
    aa.title,
    aa.published_at,
    CASE WHEN aa.analysis_status = 'completed' THEN 'analyzed' ELSE aa.analysis_status END
FROM public.analyzed_articles aa
JOIN public.content_sources cs
  ON cs.source_type = 'newspaper'
 AND cs.source_key = LOWER(BTRIM(aa.source_name))
ON CONFLICT (source_type, source_item_id) DO NOTHING;

ALTER TABLE public.analyzed_articles
    ADD COLUMN IF NOT EXISTS source_document_id BIGINT;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conname = 'analyzed_articles_source_document_id_fkey'
          AND conrelid = 'public.analyzed_articles'::regclass
    ) THEN
        ALTER TABLE public.analyzed_articles
            ADD CONSTRAINT analyzed_articles_source_document_id_fkey
            FOREIGN KEY (source_document_id)
            REFERENCES public.source_documents(id)
            ON DELETE SET NULL;
    END IF;
END $$;

CREATE UNIQUE INDEX IF NOT EXISTS idx_analyzed_articles_source_document_id
    ON public.analyzed_articles (source_document_id)
    WHERE source_document_id IS NOT NULL;

UPDATE public.analyzed_articles aa
SET source_document_id = sd.id
FROM public.source_documents sd
WHERE sd.source_type = 'newspaper'
  AND sd.source_item_id = aa.canonical_url
  AND aa.source_document_id IS DISTINCT FROM sd.id;

COMMIT;
