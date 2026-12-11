-- Phase 2 additive migration: evidence-based channel ranking, separate
-- transcript acquisition states, and reviewed source-level policies.
--
-- This migration does not create permission grants, does not authorize any
-- source, and does not change newspaper rows. It only adds storage and the
-- nullable timing support required for provider transcripts without timecodes.
BEGIN;

-- ---------------------------------------------------------------------------
-- 1. Untimed provider transcript support
-- ---------------------------------------------------------------------------
-- The existing pipeline rejected plain-text provider output because both
-- offsets were NOT NULL. A null pair is now a deliberate "untimed" marker.
ALTER TABLE public.document_transcript_segments
    ALTER COLUMN start_ms DROP NOT NULL;

ALTER TABLE public.document_transcript_segments
    DROP CONSTRAINT IF EXISTS document_transcript_segments_start_ms_check;
ALTER TABLE public.document_transcript_segments
    DROP CONSTRAINT IF EXISTS document_transcript_segments_check;
ALTER TABLE public.document_transcript_segments
    DROP CONSTRAINT IF EXISTS document_transcript_segments_timing_check;
ALTER TABLE public.document_transcript_segments
    ADD CONSTRAINT document_transcript_segments_timing_check
    CHECK (
        (start_ms IS NULL AND end_ms IS NULL)
        OR (start_ms IS NOT NULL AND start_ms >= 0
            AND (end_ms IS NULL OR end_ms >= start_ms))
    );

ALTER TABLE public.document_transcripts
    ADD COLUMN IF NOT EXISTS timestamps_available BOOLEAN NOT NULL DEFAULT TRUE;

-- Existing rows default to TRUE only when every stored segment actually has an
-- offset. A transcript with any untimed segment must not claim timestamps.
UPDATE public.document_transcripts t
   SET timestamps_available = NOT EXISTS (
       SELECT 1
         FROM public.document_transcript_segments s
        WHERE s.transcript_id = t.id
          AND s.start_ms IS NULL
   );

-- ---------------------------------------------------------------------------
-- 2. Channel scoring and verification evidence
-- ---------------------------------------------------------------------------
ALTER TABLE public.youtube_channel_registry
    ADD COLUMN IF NOT EXISTS verification_tier TEXT,
    ADD COLUMN IF NOT EXISTS classification TEXT,
    ADD COLUMN IF NOT EXISTS source_type TEXT,
    ADD COLUMN IF NOT EXISTS publisher_name TEXT,
    ADD COLUMN IF NOT EXISTS identity_evidence_url TEXT,
    ADD COLUMN IF NOT EXISTS identity_evidence_note TEXT,
    ADD COLUMN IF NOT EXISTS research_provisional_score NUMERIC(5,2),
    ADD COLUMN IF NOT EXISTS score_breakdown JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS score_confidence TEXT,
    ADD COLUMN IF NOT EXISTS verified_ranking_position INTEGER,
    ADD COLUMN IF NOT EXISTS last_scored_at TIMESTAMPTZ;

ALTER TABLE public.youtube_channel_registry
    DROP CONSTRAINT IF EXISTS youtube_channel_registry_ranking_score_check;
ALTER TABLE public.youtube_channel_registry
    ADD CONSTRAINT youtube_channel_registry_ranking_score_check
    CHECK (ranking_score IS NULL OR ranking_score BETWEEN 0 AND 100);

CREATE TABLE IF NOT EXISTS public.youtube_channel_score_evidence (
    id BIGSERIAL PRIMARY KEY,
    registry_channel_id BIGINT NOT NULL
        REFERENCES public.youtube_channel_registry(id) ON DELETE CASCADE,
    criterion TEXT NOT NULL,
    score NUMERIC(5,2) NOT NULL CHECK (score BETWEEN 0 AND 100),
    weight NUMERIC(5,4) NOT NULL CHECK (weight BETWEEN 0 AND 1),
    rationale TEXT NOT NULL,
    evidence_urls TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    confidence TEXT NOT NULL DEFAULT 'low'
        CHECK (confidence IN ('high', 'medium', 'low')),
    observed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (registry_channel_id, criterion)
);

CREATE INDEX IF NOT EXISTS idx_youtube_channel_score_evidence_channel
    ON public.youtube_channel_score_evidence (registry_channel_id, criterion);

-- ---------------------------------------------------------------------------
-- 3. Reviewed source-level policies
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.youtube_source_policies (
    id BIGSERIAL PRIMARY KEY,
    policy_reference TEXT NOT NULL UNIQUE,
    channel_name TEXT NOT NULL,
    channel_id TEXT,
    publisher_name TEXT,
    video_id TEXT,
    policy_scope TEXT NOT NULL DEFAULT 'channel'
        CHECK (policy_scope IN ('channel', 'publisher', 'video')),
    authorization_basis TEXT NOT NULL
        CHECK (authorization_basis IN ('creator_supplied', 'licensed_provider', 'other_documented')),
    allowed_operations JSONB NOT NULL,
    retention_policy TEXT NOT NULL DEFAULT 'indefinite'
        CHECK (retention_policy IN ('indefinite', 'until')),
    retention_until TIMESTAMPTZ,
    reviewer TEXT NOT NULL,
    reviewed_at TIMESTAMPTZ NOT NULL,
    evidence_url TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'draft'
        CHECK (status IN ('active', 'expired', 'revoked', 'draft')),
    expires_at TIMESTAMPTZ,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT youtube_source_policies_channel_scope
        CHECK (policy_scope <> 'channel' OR (channel_id IS NOT NULL AND BTRIM(channel_id) <> '')),
    CONSTRAINT youtube_source_policies_video_scope
        CHECK (policy_scope <> 'video' OR (video_id IS NOT NULL AND BTRIM(video_id) <> '')),
    CONSTRAINT youtube_source_policies_publisher_scope
        CHECK (policy_scope <> 'publisher' OR BTRIM(COALESCE(publisher_name, channel_name)) <> ''),
    CONSTRAINT youtube_source_policies_retention
        CHECK (retention_policy <> 'until' OR retention_until IS NOT NULL),
    CONSTRAINT youtube_source_policies_active_evidence
        CHECK (status <> 'active' OR (
            BTRIM(reviewer) <> ''
            AND reviewed_at IS NOT NULL
            AND evidence_url LIKE 'https://%'
        ))
);

CREATE INDEX IF NOT EXISTS idx_youtube_source_policies_scope
    ON public.youtube_source_policies (policy_scope, channel_id, video_id, status);

-- ---------------------------------------------------------------------------
-- 4. Per-video acquisition state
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
    media_available BOOLEAN NOT NULL DEFAULT FALSE,
    media_authorized BOOLEAN NOT NULL DEFAULT FALSE,
    media_source_note TEXT,
    processing_provider TEXT,
    processing_job_approved BOOLEAN NOT NULL DEFAULT FALSE,
    processing_service_approved BOOLEAN NOT NULL DEFAULT FALSE,
    source_policy_id BIGINT REFERENCES public.youtube_source_policies(id),
    status TEXT NOT NULL DEFAULT 'metadata_only'
        CHECK (status IN (
            'metadata_only', 'transcript_available', 'transcription_required',
            'awaiting_media_permission', 'awaiting_processing_approval',
            'awaiting_usage_review', 'ready_for_rag', 'rejected'
        )),
    status_reason TEXT,
    next_action TEXT,
    availability_checked BOOLEAN NOT NULL DEFAULT FALSE,
    last_assessed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_youtube_video_acquisitions_status
    ON public.youtube_video_acquisitions (status, last_assessed_at DESC);
CREATE INDEX IF NOT EXISTS idx_youtube_video_acquisitions_channel
    ON public.youtube_video_acquisitions (channel_id, published_at DESC);

CREATE TABLE IF NOT EXISTS public.youtube_acquisition_events (
    id BIGSERIAL PRIMARY KEY,
    video_id TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    reason TEXT,
    actor TEXT NOT NULL DEFAULT 'system',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_youtube_acquisition_events_video
    ON public.youtube_acquisition_events (video_id, created_at DESC);

-- ---------------------------------------------------------------------------
-- 5. Read surface for the dashboard (no writes, no authorization)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW public.youtube_channel_dashboard AS
SELECT
    r.id,
    r.candidate_key,
    r.channel_name,
    r.official_channel_url,
    r.channel_id,
    r.parent_media_organization,
    r.content_owner,
    r.ownership_evidence_status,
    r.organization_country,
    r.language,
    r.news_category,
    r.geographic_coverage,
    r.editorial_topics,
    r.verification_status,
    r.verification_tier,
    r.classification,
    r.identity_evidence_url,
    r.identity_evidence_note,
    r.ranking_score,
    r.verified_ranking_position,
    r.score_confidence,
    r.score_breakdown,
    r.research_provisional_score,
    r.last_scored_at
FROM public.youtube_channel_registry r
WHERE r.verification_status <> 'excluded';

COMMIT;
