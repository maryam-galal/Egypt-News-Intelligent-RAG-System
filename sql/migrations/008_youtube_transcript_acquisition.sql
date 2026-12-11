-- Phase 3 additive migration: automated transcript acquisition state, isolated
-- staging for real-source transcripts pending usage review, and an explicit
-- "indexed" lifecycle state distinct from "ready_for_rag".
--
-- This migration creates no permission grant, authorizes no source, and does
-- not write to document_transcripts, article_chunks, or newspaper rows.
BEGIN;

-- ---------------------------------------------------------------------------
-- 1. Acquisition lifecycle: add explicit "indexed"
-- ---------------------------------------------------------------------------
ALTER TABLE public.youtube_video_acquisitions
    DROP CONSTRAINT IF EXISTS youtube_video_acquisitions_status_check;
ALTER TABLE public.youtube_video_acquisitions
    ADD CONSTRAINT youtube_video_acquisitions_status_check
    CHECK (status IN (
        'metadata_only', 'transcript_available', 'transcription_required',
        'awaiting_media_permission', 'awaiting_processing_approval',
        'awaiting_usage_review', 'ready_for_rag', 'indexed', 'rejected'
    ));

-- ---------------------------------------------------------------------------
-- 2. Isolated staging for acquired real-source transcripts
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.youtube_transcript_staging (
    id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL,
    transcript_sha256 TEXT NOT NULL,
    channel_id TEXT,
    channel_name TEXT,
    title TEXT NOT NULL,
    published_at TIMESTAMPTZ,
    video_url TEXT NOT NULL,
    source_document_id BIGINT,
    acquisition_method TEXT NOT NULL CHECK (acquisition_method IN (
        'publisher_transcript', 'youtube_caption', 'cohere'
    )),
    provenance TEXT NOT NULL CHECK (provenance IN (
        'creator_provided_caption', 'licensed_provider_transcript',
        'asr_from_authorized_audio', 'public_youtube_transcript_ui'
    )),
    language TEXT NOT NULL DEFAULT 'ar',
    source_url TEXT,
    original_text TEXT NOT NULL,
    normalized_segments JSONB NOT NULL,
    segment_count INTEGER NOT NULL CHECK (segment_count > 0),
    timestamps_available BOOLEAN NOT NULL,
    duration_represented_ms BIGINT,
    validation_status TEXT NOT NULL DEFAULT 'not_validated'
        CHECK (validation_status IN ('validated', 'invalid', 'not_validated')),
    validation_errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    quality_report JSONB NOT NULL DEFAULT '{}'::jsonb,
    usage_review_status TEXT NOT NULL DEFAULT 'awaiting_usage_review'
        CHECK (usage_review_status IN (
            'not_assessed', 'awaiting_usage_review', 'approved', 'rejected'
        )),
    processing_provider TEXT,
    processing_model TEXT,
    processing_seconds NUMERIC(10, 3),
    is_real_source BOOLEAN NOT NULL DEFAULT TRUE,
    notes TEXT,
    acquired_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (video_id, transcript_sha256)
);

CREATE INDEX IF NOT EXISTS idx_youtube_transcript_staging_review
    ON public.youtube_transcript_staging (usage_review_status, acquired_at DESC);
CREATE INDEX IF NOT EXISTS idx_youtube_transcript_staging_video
    ON public.youtube_transcript_staging (video_id, acquired_at DESC);

-- ---------------------------------------------------------------------------
-- 3. Per-attempt audit trail (no transcript text stored here)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.youtube_acquisition_attempts (
    id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL,
    method TEXT NOT NULL CHECK (method IN (
        'publisher_transcript', 'youtube_caption', 'cohere'
    )),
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
-- 4. Link acquisition state to validation and staging
-- ---------------------------------------------------------------------------
ALTER TABLE public.youtube_video_acquisitions
    ADD COLUMN IF NOT EXISTS acquisition_method TEXT,
    ADD COLUMN IF NOT EXISTS transcript_validation_status TEXT NOT NULL DEFAULT 'not_validated',
    ADD COLUMN IF NOT EXISTS transcript_sha256 TEXT,
    ADD COLUMN IF NOT EXISTS transcript_segment_count INTEGER,
    ADD COLUMN IF NOT EXISTS transcript_duration_ms BIGINT,
    ADD COLUMN IF NOT EXISTS staged_transcript_id BIGINT
        REFERENCES public.youtube_transcript_staging(id),
    ADD COLUMN IF NOT EXISTS last_error TEXT,
    ADD COLUMN IF NOT EXISTS attempts JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS processing_model TEXT,
    ADD COLUMN IF NOT EXISTS processing_seconds NUMERIC(10, 3),
    ADD COLUMN IF NOT EXISTS usage_review_status TEXT NOT NULL DEFAULT 'not_assessed',
    ADD COLUMN IF NOT EXISTS synthetic_policy_ignored BOOLEAN NOT NULL DEFAULT FALSE;

ALTER TABLE public.youtube_video_acquisitions
    DROP CONSTRAINT IF EXISTS youtube_video_acquisitions_acquisition_provenance_check;
ALTER TABLE public.youtube_video_acquisitions
    ADD CONSTRAINT youtube_video_acquisitions_acquisition_provenance_check
    CHECK (acquisition_method IS NULL OR acquisition_method IN (
        'publisher_transcript', 'youtube_caption', 'cohere'
    ));

ALTER TABLE public.youtube_video_acquisitions
    DROP CONSTRAINT IF EXISTS youtube_video_acquisitions_validation_status_check;
ALTER TABLE public.youtube_video_acquisitions
    ADD CONSTRAINT youtube_video_acquisitions_validation_status_check
    CHECK (transcript_validation_status IN ('validated', 'invalid', 'not_validated'));

ALTER TABLE public.youtube_video_acquisitions
    DROP CONSTRAINT IF EXISTS youtube_video_acquisitions_usage_review_status_check;
ALTER TABLE public.youtube_video_acquisitions
    ADD CONSTRAINT youtube_video_acquisitions_usage_review_status_check
    CHECK (usage_review_status IN (
        'not_assessed', 'awaiting_usage_review', 'approved', 'rejected'
    ));

COMMIT;
