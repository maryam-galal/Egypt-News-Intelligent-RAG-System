-- Add support for transcripts copied from the public YouTube transcript UI
-- and segments whose source provides a start offset but no end offset.
-- No authorization is granted by this provenance value.
BEGIN;

ALTER TABLE public.document_transcript_segments
    ALTER COLUMN end_ms DROP NOT NULL;
-- Existing end_ms >= start_ms CHECK remains valid: PostgreSQL CHECK constraints
-- accept NULL, while start_ms remains NOT NULL and non-negative.

ALTER TABLE public.document_transcripts
    DROP CONSTRAINT IF EXISTS document_transcripts_provenance_check;
ALTER TABLE public.document_transcripts
    ADD CONSTRAINT document_transcripts_provenance_check
    CHECK (provenance IN (
        'creator_provided_caption', 'licensed_provider_transcript',
        'asr_from_authorized_audio', 'public_youtube_transcript_ui'
    ));

COMMIT;

-- Rollback (only after removing records using the new provenance and ensuring
-- no segment has end_ms IS NULL): restore the original CHECK values and NOT NULL.
-- ALTER TABLE public.document_transcripts DROP CONSTRAINT document_transcripts_provenance_check;
-- ALTER TABLE public.document_transcripts ADD CONSTRAINT document_transcripts_provenance_check
--   CHECK (provenance IN ('creator_provided_caption','licensed_provider_transcript','asr_from_authorized_audio'));
-- ALTER TABLE public.document_transcript_segments ALTER COLUMN end_ms SET NOT NULL;
