-- Additive schema consistency and safety migration.
-- Strictly non-destructive: zero DROP TABLE, TRUNCATE, DROP COLUMN, or DELETE.
-- Reconciles CHECK constraints across 004/005/006/007/008/009, ensures
-- discussion_date exists, prevents duplicate public transcripts when
-- permission_id IS NULL, and creates an additive schema_migrations ledger.
BEGIN;

CREATE TABLE IF NOT EXISTS public.schema_migrations (
    version TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 1. Ensure analyzed_articles.discussion_date exists on all installations.
ALTER TABLE public.analyzed_articles
    ADD COLUMN IF NOT EXISTS discussion_date DATE;

-- 2. Allow NULL start_ms and end_ms on transcript segments (untimed / start-only).
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'document_transcript_segments'
    ) THEN
        ALTER TABLE public.document_transcript_segments
            ALTER COLUMN start_ms DROP NOT NULL,
            ALTER COLUMN end_ms DROP NOT NULL;
    END IF;
END $$;

-- 3. Prevent duplicate public transcripts (where permission_id IS NULL).
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'document_transcripts'
    ) THEN
        CREATE UNIQUE INDEX IF NOT EXISTS idx_document_transcripts_public_dedup
            ON public.document_transcripts (source_document_id, transcript_sha256)
            WHERE permission_id IS NULL AND is_active;
    END IF;
END $$;

-- 4. Reconcile youtube_video_acquisitions.status CHECK (ensure 'indexed' is allowed).
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'youtube_video_acquisitions'
    ) THEN
        ALTER TABLE public.youtube_video_acquisitions
            DROP CONSTRAINT IF EXISTS youtube_video_acquisitions_status_check;
        ALTER TABLE public.youtube_video_acquisitions
            ADD CONSTRAINT youtube_video_acquisitions_status_check
            CHECK (status IN (
                'metadata_only', 'transcript_available', 'transcription_required',
                'awaiting_media_permission', 'awaiting_processing_approval',
                'awaiting_usage_review', 'ready_for_rag', 'indexed', 'rejected'
            ));
    END IF;
END $$;

-- 5. Reconcile youtube_acquisition_attempts.method CHECK.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'youtube_acquisition_attempts'
    ) THEN
        ALTER TABLE public.youtube_acquisition_attempts
            DROP CONSTRAINT IF EXISTS youtube_acquisition_attempts_method_check;
        ALTER TABLE public.youtube_acquisition_attempts
            ADD CONSTRAINT youtube_acquisition_attempts_method_check
            CHECK (method IN (
                'publisher_transcript', 'youtube_caption', 'cohere', 'validation'
            ));
    END IF;
END $$;

-- 6. Reconcile youtube_transcript_staging.provenance CHECK to include public provenances.
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.tables
        WHERE table_schema = 'public' AND table_name = 'youtube_transcript_staging'
    ) THEN
        ALTER TABLE public.youtube_transcript_staging
            DROP CONSTRAINT IF EXISTS youtube_transcript_staging_provenance_check;
        ALTER TABLE public.youtube_transcript_staging
            ADD CONSTRAINT youtube_transcript_staging_provenance_check
            CHECK (provenance IN (
                'creator_provided_caption', 'licensed_provider_transcript',
                'asr_from_authorized_audio', 'public_youtube_transcript_ui',
                'publisher_public_transcript', 'youtube_manual_caption',
                'youtube_auto_caption', 'asr_from_public_audio'
            ));
    END IF;
END $$;

INSERT INTO public.schema_migrations (version, description)
VALUES ('010_schema_consistency_and_safety', 'Reconcile additive constraints, public transcript dedup index, and discussion_date')
ON CONFLICT (version) DO NOTHING;

COMMIT;
