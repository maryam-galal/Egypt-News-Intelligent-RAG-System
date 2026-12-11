-- Public YouTube / publisher transcript acquisition and RAG eligibility.
--
-- This migration is additive. It does not create or modify permission grants,
-- does not change newspaper rows, and does not remove existing transcripts.
-- Public transcripts are stored with permission_id = NULL and an explicit
-- public provenance value. The existing permission-backed path is retained.
BEGIN;

-- ---------------------------------------------------------------------------
-- 1. Allow public transcripts without a permission grant
-- ---------------------------------------------------------------------------
ALTER TABLE public.document_transcripts
    ALTER COLUMN permission_id DROP NOT NULL;

ALTER TABLE public.document_transcripts
    ADD COLUMN IF NOT EXISTS timestamps_available BOOLEAN NOT NULL DEFAULT TRUE,
    ADD COLUMN IF NOT EXISTS acquisition_method TEXT,
    ADD COLUMN IF NOT EXISTS provider TEXT,
    ADD COLUMN IF NOT EXISTS model TEXT,
    ADD COLUMN IF NOT EXISTS source_url TEXT,
    ADD COLUMN IF NOT EXISTS duration_ms BIGINT,
    ADD COLUMN IF NOT EXISTS acquisition_metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

-- Existing rows keep their real timing state. A transcript with any untimed
-- segment must not claim timestamps.
UPDATE public.document_transcripts t
   SET timestamps_available = NOT EXISTS (
       SELECT 1 FROM public.document_transcript_segments s
        WHERE s.transcript_id = t.id AND s.start_ms IS NULL
   );

-- Provider captions can carry a start offset without an end offset; audio
-- chunks are timed as a whole. Both are valid.
ALTER TABLE public.document_transcript_segments
    ALTER COLUMN start_ms DROP NOT NULL;

ALTER TABLE public.document_transcripts
    DROP CONSTRAINT IF EXISTS document_transcripts_provenance_check;
ALTER TABLE public.document_transcripts
    ADD CONSTRAINT document_transcripts_provenance_check
    CHECK (provenance IN (
        'creator_provided_caption', 'licensed_provider_transcript',
        'asr_from_authorized_audio', 'public_youtube_transcript_ui',
        'publisher_public_transcript', 'youtube_manual_caption',
        'youtube_auto_caption', 'asr_from_public_audio'
    ));

-- One active transcript per source document. Re-processing the same video must
-- update/reuse the current transcript instead of creating a second active row.
WITH ranked AS (
    SELECT id, ROW_NUMBER() OVER (
        PARTITION BY source_document_id ORDER BY created_at DESC, id DESC
    ) AS version_rank
    FROM public.document_transcripts
)
UPDATE public.document_transcripts dt
   SET is_active = (ranked.version_rank = 1)
  FROM ranked
 WHERE ranked.id = dt.id;

CREATE UNIQUE INDEX IF NOT EXISTS idx_document_transcripts_one_active
    ON public.document_transcripts (source_document_id)
    WHERE is_active;

CREATE INDEX IF NOT EXISTS idx_document_transcripts_public_active
    ON public.document_transcripts (source_document_id, created_at DESC)
    WHERE is_active AND permission_id IS NULL;

-- ---------------------------------------------------------------------------
-- 2. Acquisition state and per-attempt audit
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.youtube_video_acquisitions (
    id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL UNIQUE,
    channel_id TEXT,
    channel_name TEXT,
    title TEXT NOT NULL,
    published_at TIMESTAMPTZ,
    video_url TEXT NOT NULL,
    publisher_transcript_available BOOLEAN,
    youtube_caption_available BOOLEAN,
    caption_language TEXT,
    caption_kind TEXT,
    transcript_acquired BOOLEAN NOT NULL DEFAULT FALSE,
    transcript_id BIGINT REFERENCES public.document_transcripts(id),
    transcript_provenance TEXT,
    transcript_has_timestamps BOOLEAN,
    transcript_indexed BOOLEAN NOT NULL DEFAULT FALSE,
    rag_indexed BOOLEAN NOT NULL DEFAULT FALSE,
    media_available BOOLEAN NOT NULL DEFAULT FALSE,
    media_authorized BOOLEAN NOT NULL DEFAULT FALSE,
    media_source_note TEXT,
    processing_provider TEXT,
    processing_job_approved BOOLEAN NOT NULL DEFAULT FALSE,
    processing_service_approved BOOLEAN NOT NULL DEFAULT FALSE,
    source_policy_id BIGINT,
    policy_reference TEXT,
    status TEXT NOT NULL DEFAULT 'metadata_only'
        CHECK (status IN (
            'metadata_only', 'transcript_available', 'transcription_required',
            'awaiting_media_permission', 'awaiting_processing_approval',
            'awaiting_usage_review', 'ready_for_rag', 'indexed', 'rejected'
        )),
    status_reason TEXT,
    next_action TEXT,
    availability_checked BOOLEAN NOT NULL DEFAULT FALSE,
    acquisition_method TEXT,
    provider TEXT,
    model TEXT,
    language TEXT,
    transcript_sha256 TEXT,
    transcript_segment_count INTEGER,
    transcript_duration_ms BIGINT,
    audio_retained BOOLEAN NOT NULL DEFAULT FALSE,
    audio_path TEXT,
    last_error TEXT,
    attempts JSONB NOT NULL DEFAULT '[]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_assessed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE public.youtube_video_acquisitions
    ADD COLUMN IF NOT EXISTS rag_indexed BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS policy_reference TEXT,
    ADD COLUMN IF NOT EXISTS acquisition_method TEXT,
    ADD COLUMN IF NOT EXISTS provider TEXT,
    ADD COLUMN IF NOT EXISTS model TEXT,
    ADD COLUMN IF NOT EXISTS language TEXT,
    ADD COLUMN IF NOT EXISTS transcript_sha256 TEXT,
    ADD COLUMN IF NOT EXISTS transcript_segment_count INTEGER,
    ADD COLUMN IF NOT EXISTS transcript_duration_ms BIGINT,
    ADD COLUMN IF NOT EXISTS audio_retained BOOLEAN NOT NULL DEFAULT FALSE,
    ADD COLUMN IF NOT EXISTS audio_path TEXT,
    ADD COLUMN IF NOT EXISTS last_error TEXT,
    ADD COLUMN IF NOT EXISTS attempts JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

CREATE INDEX IF NOT EXISTS idx_youtube_video_acquisitions_status
    ON public.youtube_video_acquisitions (status, last_assessed_at DESC);
CREATE INDEX IF NOT EXISTS idx_youtube_video_acquisitions_channel
    ON public.youtube_video_acquisitions (channel_id, published_at DESC);

CREATE TABLE IF NOT EXISTS public.youtube_acquisition_attempts (
    id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL,
    method TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('succeeded', 'failed', 'skipped')),
    reason TEXT NOT NULL,
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    provider TEXT,
    model TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_youtube_acquisition_attempts_video
    ON public.youtube_acquisition_attempts (video_id, created_at DESC);

-- ---------------------------------------------------------------------------
-- 3. RAG-visible view: newspaper + permission-backed + public transcripts
-- ---------------------------------------------------------------------------
-- eligible_gold_articles is intentionally left unchanged for dashboard counts.
-- Retrieval and chunk syncing use this wider view so public transcript evidence
-- is answerable without inventing a permission grant.
CREATE OR REPLACE VIEW public.eligible_rag_articles AS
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
