-- Independent research registry for candidate channels.
-- This stores organization/channel research metadata and evidence only. It is
-- deliberately separate from source_documents and contains no YouTube API data.
-- All candidates begin unverified; ingestion is disabled by default.

BEGIN;

CREATE TABLE IF NOT EXISTS public.youtube_channel_registry (
    id BIGSERIAL PRIMARY KEY,
    candidate_key TEXT NOT NULL UNIQUE,
    channel_name TEXT NOT NULL,
    official_channel_url TEXT,
    channel_id TEXT,
    parent_media_organization TEXT,
    content_owner TEXT,
    ownership_evidence_status TEXT NOT NULL DEFAULT 'unknown'
        CHECK (ownership_evidence_status IN ('verified', 'reported', 'unknown')),
    organization_country TEXT,
    language TEXT,
    dialect TEXT,
    news_category TEXT,
    geographic_coverage TEXT,
    editorial_topics TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    last_activity_observed_at TIMESTAMPTZ,
    activity_evidence_note TEXT,
    verification_status TEXT NOT NULL DEFAULT 'candidate'
        CHECK (verification_status IN ('candidate', 'needs_review', 'identity_verified', 'excluded')),
    egypt_relevance_score NUMERIC(3,2)
        CHECK (egypt_relevance_score IS NULL OR egypt_relevance_score BETWEEN 1 AND 5),
    breadth_score NUMERIC(3,2)
        CHECK (breadth_score IS NULL OR breadth_score BETWEEN 1 AND 5),
    publishing_activity_score NUMERIC(3,2)
        CHECK (publishing_activity_score IS NULL OR publishing_activity_score BETWEEN 1 AND 5),
    egypt_geographic_coverage_score NUMERIC(3,2)
        CHECK (egypt_geographic_coverage_score IS NULL OR egypt_geographic_coverage_score BETWEEN 1 AND 5),
    ownership_credibility_score NUMERIC(3,2)
        CHECK (ownership_credibility_score IS NULL OR ownership_credibility_score BETWEEN 1 AND 5),
    ranking_score NUMERIC(5,2)
        CHECK (ranking_score IS NULL OR ranking_score BETWEEN 20 AND 100),
    ranking_position INTEGER CHECK (ranking_position IS NULL OR ranking_position > 0),
    inclusion_reason TEXT,
    exclusion_reason TEXT,
    api_ingestion_enabled BOOLEAN NOT NULL DEFAULT FALSE,
    researched_at TIMESTAMPTZ,
    reviewed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT youtube_channel_registry_channel_id_key UNIQUE (channel_id),
    CONSTRAINT youtube_channel_registry_url_key UNIQUE (official_channel_url),
    CONSTRAINT youtube_channel_registry_channel_id_nonblank
        CHECK (channel_id IS NULL OR BTRIM(channel_id) <> ''),
    CONSTRAINT youtube_channel_registry_url_nonblank
        CHECK (official_channel_url IS NULL OR BTRIM(official_channel_url) <> '')
);

CREATE INDEX IF NOT EXISTS idx_youtube_channel_registry_verification
    ON public.youtube_channel_registry (verification_status, ranking_position);

CREATE INDEX IF NOT EXISTS idx_youtube_channel_registry_owner
    ON public.youtube_channel_registry (content_owner, ownership_evidence_status);

CREATE TABLE IF NOT EXISTS public.youtube_channel_registry_evidence (
    id BIGSERIAL PRIMARY KEY,
    registry_channel_id BIGINT NOT NULL
        REFERENCES public.youtube_channel_registry(id),
    evidence_role TEXT NOT NULL
        CHECK (evidence_role IN ('identity', 'ownership', 'country', 'language', 'coverage', 'topics', 'activity', 'other')),
    source_class TEXT NOT NULL
        CHECK (source_class IN ('organization_primary', 'independent', 'public_record', 'search_index', 'authorized_api', 'other')),
    source_title TEXT,
    source_url TEXT NOT NULL,
    evidence_note TEXT,
    observed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (registry_channel_id, evidence_role, source_url)
);

CREATE INDEX IF NOT EXISTS idx_youtube_channel_registry_evidence_channel
    ON public.youtube_channel_registry_evidence (registry_channel_id, evidence_role);

COMMIT;
