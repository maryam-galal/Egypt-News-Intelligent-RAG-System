-- Additive safety and temporal support; historical evidence rows are retained.
BEGIN;

ALTER TABLE public.document_permissions
    ADD COLUMN IF NOT EXISTS reviewed_by TEXT,
    ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ;

ALTER TABLE public.document_transcripts
    ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE;

WITH ranked_transcripts AS (
    SELECT id, ROW_NUMBER() OVER (
        PARTITION BY source_document_id ORDER BY created_at DESC, id DESC
    ) AS version_rank
    FROM public.document_transcripts
)
UPDATE public.document_transcripts dt
SET is_active = (rt.version_rank = 1)
FROM ranked_transcripts rt
WHERE rt.id = dt.id;

CREATE INDEX IF NOT EXISTS idx_document_transcripts_active_source
    ON public.document_transcripts (source_document_id, created_at DESC)
    WHERE is_active;

ALTER TABLE public.analyzed_articles
    ADD COLUMN IF NOT EXISTS discussion_date DATE;

ALTER TABLE public.article_chunks
    ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE;

UPDATE public.article_chunks ac
SET is_active = (ac.transcript_id IS NULL OR EXISTS (
    SELECT 1 FROM public.document_transcripts dt
    WHERE dt.id = ac.transcript_id AND dt.is_active
));

CREATE INDEX IF NOT EXISTS idx_article_chunks_active_article
    ON public.article_chunks (article_id, chunk_index)
    WHERE is_active;

CREATE OR REPLACE VIEW public.eligible_gold_articles AS
SELECT aa.*
FROM public.analyzed_articles aa
WHERE aa.source_document_id IS NULL
   OR EXISTS (
        SELECT 1 FROM public.source_documents sd
        WHERE sd.id = aa.source_document_id AND sd.source_type = 'newspaper'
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

COMMIT;
