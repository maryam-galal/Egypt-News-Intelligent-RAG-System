BEGIN;

WITH upserted AS (
    INSERT INTO youtube_channel_registry (
        candidate_key,
        channel_name,
        official_channel_url,
        channel_id,
        parent_media_organization,
        organization_country,
        language,
        news_category,
        geographic_coverage,
        editorial_topics,
        ownership_evidence_status,
        verification_status,
        inclusion_reason,
        api_ingestion_enabled,
        researched_at
    )
    VALUES
    (
        'bbc_news_arabic',
        'BBC News عربي',
        'https://www.youtube.com/channel/UCelk6aHijZq-GJBBB9YpReA',
        'UCelk6aHijZq-GJBBB9YpReA',
        'BBC',
        'United Kingdom',
        'Arabic',
        'News',
        'Egypt and international',
        ARRAY['Egypt news', 'international news', 'politics', 'economy'],
        'unknown',
        'identity_verified',
        'YouTube channel identity verified; ownership and transcript permissions require separate review.',
        FALSE,
        NOW()
    ),
    (
        'extra_news_egypt',
        'eXtra News',
        'https://www.youtube.com/channel/UCGyS7uRX_tmdfAgf-4tsUlg',
        'UCGyS7uRX_tmdfAgf-4tsUlg',
        'United Media Services (UMS)',
        'Egypt',
        'Arabic',
        'News',
        'Egypt and international',
        ARRAY['Egypt news', 'politics', 'economy', 'local news'],
        'unknown',
        'identity_verified',
        'YouTube channel identity verified; UMS listing provides additional organizational context. Ownership and transcript permissions require separate review.',
        FALSE,
        NOW()
    )
    ON CONFLICT (candidate_key)
    DO UPDATE SET
        channel_name = EXCLUDED.channel_name,
        official_channel_url = EXCLUDED.official_channel_url,
        channel_id = EXCLUDED.channel_id,
        verification_status = EXCLUDED.verification_status,
        api_ingestion_enabled = FALSE,
        updated_at = NOW()
    RETURNING id, candidate_key
)
INSERT INTO youtube_channel_registry_evidence (
    registry_channel_id,
    evidence_role,
    source_class,
    source_title,
    source_url,
    evidence_note,
    observed_at
)
SELECT
    u.id,
    e.evidence_role,
    e.source_class,
    e.source_title,
    e.source_url,
    e.evidence_note,
    NOW()
FROM upserted u
JOIN (
    VALUES
    (
        'bbc_news_arabic',
        'identity',
        'other',
        'BBC News عربي YouTube channel',
        'https://www.youtube.com/channel/UCelk6aHijZq-GJBBB9YpReA',
        'Official channel page and verified-channel identity. This is not evidence of transcript reuse permission.'
    ),
    (
        'extra_news_egypt',
        'identity',
        'other',
        'eXtra News YouTube channel',
        'https://www.youtube.com/channel/UCGyS7uRX_tmdfAgf-4tsUlg',
        'Official channel page and verified-channel identity. This is not evidence of transcript reuse permission.'
    ),
    (
        'extra_news_egypt',
        'other',
        'organization_primary',
        'UMS official TV channels page',
        'https://ums.com.eg/en/tv-channels-en/',
        'UMS lists Extra News among its TV channels. This supports organizational context but does not independently prove control of the specific YouTube account or transcript reuse rights.'
    )
) AS e(candidate_key, evidence_role, source_class, source_title, source_url, evidence_note)
    ON e.candidate_key = u.candidate_key
ON CONFLICT (registry_channel_id, evidence_role, source_url)
DO NOTHING;

COMMIT;
