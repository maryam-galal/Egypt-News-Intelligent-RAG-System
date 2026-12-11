-- Additive storage for explicitly authorized transcript evidence.
-- Existing Gold tables and newspaper rows are unchanged.
BEGIN;

ALTER TABLE public.document_permissions
    ADD COLUMN IF NOT EXISTS authorization_basis TEXT,
    ADD COLUMN IF NOT EXISTS license_reference TEXT,
    ADD COLUMN IF NOT EXISTS authorization_evidence_url TEXT,
    ADD COLUMN IF NOT EXISTS retention_policy TEXT,
    ADD COLUMN IF NOT EXISTS retention_until TIMESTAMPTZ;

CREATE UNIQUE INDEX IF NOT EXISTS idx_document_permissions_grant_identity
    ON public.document_permissions (source_document_id, grant_reference)
    WHERE grant_reference IS NOT NULL;

CREATE TABLE IF NOT EXISTS public.document_transcripts (
    id BIGSERIAL PRIMARY KEY,
    source_document_id BIGINT NOT NULL REFERENCES public.source_documents(id),
    permission_id BIGINT NOT NULL REFERENCES public.document_permissions(id),
    provenance TEXT NOT NULL CHECK (provenance IN ('creator_provided_caption', 'licensed_provider_transcript', 'asr_from_authorized_audio')),
    language TEXT NOT NULL,
    transcript_sha256 CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source_document_id, permission_id, transcript_sha256),
    UNIQUE (id, source_document_id)
);

CREATE TABLE IF NOT EXISTS public.document_transcript_segments (
    id BIGSERIAL PRIMARY KEY,
    transcript_id BIGINT NOT NULL REFERENCES public.document_transcripts(id),
    sequence INTEGER NOT NULL CHECK (sequence >= 0),
    start_ms BIGINT NOT NULL CHECK (start_ms >= 0),
    end_ms BIGINT NOT NULL CHECK (end_ms >= start_ms),
    speaker_label TEXT,
    discourse_role TEXT NOT NULL,
    segment_text TEXT NOT NULL CHECK (BTRIM(segment_text) <> ''),
    UNIQUE (transcript_id, sequence)
);

ALTER TABLE public.article_chunks
    ADD COLUMN IF NOT EXISTS transcript_id BIGINT,
    ADD COLUMN IF NOT EXISTS evidence_start_ms BIGINT,
    ADD COLUMN IF NOT EXISTS evidence_end_ms BIGINT,
    ADD COLUMN IF NOT EXISTS discourse_role TEXT;

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'article_chunks_transcript_id_fkey') THEN
        ALTER TABLE public.article_chunks ADD CONSTRAINT article_chunks_transcript_id_fkey
            FOREIGN KEY (transcript_id) REFERENCES public.document_transcripts(id);
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_document_transcripts_source
    ON public.document_transcripts (source_document_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_transcript_segments_order
    ON public.document_transcript_segments (transcript_id, sequence);

-- Shared read surface for Gold-backed APIs and dashboards. A YouTube-derived
-- Gold row is exposed only while its grant allows display and aggregation.
CREATE OR REPLACE VIEW public.eligible_gold_articles AS
SELECT aa.*
FROM public.analyzed_articles aa
WHERE aa.source_document_id IS NULL
   OR EXISTS (
        SELECT 1
        FROM public.source_documents sd
        WHERE sd.id = aa.source_document_id
          AND sd.source_type = 'newspaper'
   )
   OR EXISTS (
        SELECT 1
        FROM public.source_documents sd
        JOIN public.document_permissions dp ON dp.source_document_id = sd.id
        WHERE sd.id = aa.source_document_id
          AND sd.source_type = 'youtube'
          AND dp.authorization_status = 'authorized'
          AND dp.revoked_at IS NULL
          AND (dp.expires_at IS NULL OR dp.expires_at > NOW())
          AND (dp.retention_until IS NULL OR dp.retention_until > NOW())
          AND dp.allowed_operations @> '["embed", "retrieve", "display", "aggregate"]'::jsonb
   );

COMMIT;
