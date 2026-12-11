-- Additive compatibility migration for approved backups that predate RAG chunks.
-- This matches the article_chunks definition in sql/gold_schema.sql.
-- Safe to apply repeatedly; this file does not alter or delete existing rows.

BEGIN;

CREATE TABLE IF NOT EXISTS public.article_chunks (
    id BIGSERIAL PRIMARY KEY,
    article_id BIGINT NOT NULL
        REFERENCES public.analyzed_articles(id) ON DELETE CASCADE,
    chunk_index SMALLINT NOT NULL DEFAULT 0,
    chunk_type TEXT NOT NULL DEFAULT 'article_summary',
    chunk_text TEXT NOT NULL,
    governorate TEXT,
    category TEXT,
    source_name TEXT,
    published_at TIMESTAMPTZ,
    embedding FLOAT4[],
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (article_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_article_chunks_article_id
    ON public.article_chunks (article_id);

CREATE INDEX IF NOT EXISTS idx_article_chunks_gov_cat
    ON public.article_chunks (governorate, category);

CREATE INDEX IF NOT EXISTS idx_article_chunks_published_at
    ON public.article_chunks (published_at DESC);

CREATE INDEX IF NOT EXISTS idx_article_chunks_fts
    ON public.article_chunks USING GIN (to_tsvector('simple', chunk_text));

COMMIT;
