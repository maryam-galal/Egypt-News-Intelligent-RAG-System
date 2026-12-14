-- Add Telegram as a first-class public source type.
--
-- Telegram channel posts are publisher-published public content, so they follow
-- the same no-grant rule as newspaper articles. They are NOT treated like
-- YouTube, which requires a transcription permission grant or an eligible
-- public transcript before its evidence may be retrieved.

BEGIN;

ALTER TABLE public.content_sources
    DROP CONSTRAINT IF EXISTS content_sources_source_type_check;

ALTER TABLE public.content_sources
    ADD CONSTRAINT content_sources_source_type_check
    CHECK (source_type IN ('newspaper', 'youtube', 'telegram'));

ALTER TABLE public.source_documents
    DROP CONSTRAINT IF EXISTS source_documents_source_type_check;

ALTER TABLE public.source_documents
    ADD CONSTRAINT source_documents_source_type_check
    CHECK (source_type IN ('newspaper', 'youtube', 'telegram'));

CREATE INDEX IF NOT EXISTS idx_source_documents_type_published_at
    ON public.source_documents (source_type, published_at DESC);

-- Dashboard/eligible view: newspaper + Telegram are public sources; YouTube
-- still requires an explicit authorization grant.
CREATE OR REPLACE VIEW public.eligible_gold_articles AS
SELECT aa.*
FROM public.analyzed_articles aa
WHERE aa.source_document_id IS NULL
   OR EXISTS (
        SELECT 1 FROM public.source_documents sd
        WHERE sd.id = aa.source_document_id
          AND sd.source_type IN ('newspaper', 'telegram')
   )
   OR EXISTS (
        SELECT 1
        FROM public.source_documents sd
        JOIN public.document_permissions dp ON dp.source_document_id = sd.id
        WHERE sd.id = aa.source_document_id
          AND sd.source_type = 'youtube'
          AND dp.authorization_status = 'authorized'
          AND dp.reviewed_by IS NOT NULL AND BTRIM(dp.reviewed_by) <> ''
          AND dp.reviewed_at IS NOT NULL
          AND dp.revoked_at IS NULL
          AND (dp.expires_at IS NULL OR dp.expires_at > NOW())
          AND (dp.retention_until IS NULL OR dp.retention_until > NOW())
          AND dp.allowed_operations @> '["embed", "retrieve", "display", "aggregate"]'::jsonb
   );

-- Record the migration so operators and the schema ledger agree. The file is
-- idempotent and can be re-run safely on installations where the constraints
-- and views were applied before the ledger existed.
INSERT INTO public.schema_migrations (version, description)
VALUES ('011_telegram_sources', 'Add Telegram public source type and include it in eligible Gold/RAG views')
ON CONFLICT (version) DO NOTHING;

-- RAG view: newspaper, Telegram, permission-backed YouTube, and public
-- transcript evidence.
CREATE OR REPLACE VIEW public.eligible_rag_articles AS
SELECT aa.*
FROM public.analyzed_articles aa
WHERE aa.source_document_id IS NULL
   OR EXISTS (
        SELECT 1 FROM public.source_documents sd
        WHERE sd.id = aa.source_document_id
          AND sd.source_type IN ('newspaper', 'telegram')
   )
   OR EXISTS (
        SELECT 1
        FROM public.source_documents sd
        WHERE sd.id = aa.source_document_id
          AND sd.source_type = 'youtube'
          AND (
            EXISTS (
                SELECT 1 FROM public.document_transcripts dt
                WHERE dt.source_document_id = sd.id
                  AND dt.is_active
                  AND dt.permission_id IS NULL
                  AND dt.provenance IN (
                    'publisher_public_transcript', 'youtube_manual_caption',
                    'youtube_auto_caption', 'youtube_public_transcript_ui',
                    'asr_from_public_audio'
                  )
            )
            OR EXISTS (
                SELECT 1 FROM public.document_permissions dp
                WHERE dp.source_document_id = sd.id
                  AND dp.authorization_status = 'authorized'
                  AND dp.reviewed_by IS NOT NULL AND dp.reviewed_at IS NOT NULL
                  AND dp.revoked_at IS NULL
                  AND (dp.expires_at IS NULL OR dp.expires_at > NOW())
                  AND (dp.retention_until IS NULL OR dp.retention_until > NOW())
                  AND dp.allowed_operations @> '["embed", "retrieve", "display", "aggregate"]'::jsonb
            )
          )
   );

COMMIT;
