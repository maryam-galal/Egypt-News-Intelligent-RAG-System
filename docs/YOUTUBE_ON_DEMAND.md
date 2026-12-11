# YouTube on-demand discovery

This document describes the on-demand YouTube discovery feature: when
archive evidence is insufficient for a question, the system may search
YouTube, rank candidates, acquire transcripts within bounds, index them,
and then run a mandatory second retrieval before answering.

Discovery is **disabled by default**. It is enabled explicitly through
`.env` (see `.env.example`).

## Workflow

For a question whose archive evidence is insufficient:

1. **Retrieve** archive evidence.
2. **Assess** evidence sufficiency.
3. **Search** YouTube using queries derived from the question's topic,
   entities, location, and intent (formal and colloquial variants are
   considered; the country word is not appended to generated topic
   phrases).
4. **Rank/filter** candidates by relevance, publisher reliability,
   freshness, and language.
5. **Acquire/index** transcripts within the configured acquisition limit.
   Transcript priority is: publisher transcript → public YouTube
   captions → `yt-dlp` audio + FFmpeg chunking + Cohere transcription
   (Cohere only when explicitly enabled with a real key).
6. **Mandatory second retrieval** over the archive including the newly
   indexed material.
7. **Reassess** evidence sufficiency and **answer** only if sufficient.

If the second retrieval is still insufficient, the response is an honest
no-answer with no evidence citations. Matching videos can still be
returned separately as metadata-only suggestions, labelled as not used
as evidence.

## Configuration (all optional; see `.env.example`)

- `YOUTUBE_API_KEY` — required for live search.
- `YOUTUBE_ON_DEMAND_ENABLED=true` — enable discovery.
- `YOUTUBE_DISCOVERY_MAX_QUERIES=2`
- `YOUTUBE_DISCOVERY_MAX_RESULTS_PER_QUERY=10`
- `YOUTUBE_DISCOVERY_MAX_CANDIDATES=10`
- `YOUTUBE_DISCOVERY_MAX_ACQUISITIONS=2`
- `YOUTUBE_DISCOVERY_MIN_RELEVANCE=0.18`
- `YOUTUBE_DISCOVERY_COOLDOWN_HOURS=24`
- `YOUTUBE_DISCOVERY_RETRY_BACKOFF_HOURS=24`
- `YOUTUBE_DISCOVERY_MAX_RETRY_BACKOFF_HOURS=168`
- `YOUTUBE_DISCOVERY_API_TIMEOUT_SECONDS=20`
- `YOUTUBE_DISCOVERY_API_RETRIES=1`
- `YOUTUBE_DISCOVERY_ACQUISITION_MAX_RETRIES=0`
- `YOUTUBE_DISCOVERY_ALLOW_COHERE=false`
- `YOUTUBE_DISCOVERY_FRESHNESS_DAYS=365`
- `YOUTUBE_DISCOVERY_CACHE_TTL_MINUTES=30`
- `YOUTUBE_DISCOVERY_MAX_SUGGESTIONS=5`
- `YOUTUBE_DISCOVERY_METADATA_CACHE_FALLBACK=true`

Cohere audio fallback for on-demand acquisition stays disabled unless
`YOUTUBE_DISCOVERY_ALLOW_COHERE=true` and `COHERE_TRANSCRIPTION_ENABLED=true`
with a real `COHERE_API_KEY` are configured.

## Query plan diagnostics

Discovery query generation is explainable: the plan records the derived
queries, the limits applied, the candidate pool, per-candidate scores, and
the filtering decisions. Diagnostics never contain secrets (API keys,
transcript text is only used for ranking/indexing, not printed).

## Transcript priority

1. Publisher transcript (configured local file, public page, or caption track).
2. Public YouTube captions.
3. Public YouTube watch-page transcript UI (JSON3 or timed-text XML).
4. `yt-dlp` audio download + FFmpeg chunking + Cohere transcription.

Whisper is not used.

## Known limitations

- Live YouTube search requires `YOUTUBE_API_KEY` and a valid key with quota.
- Transcript acquisition requires public access to the video (no login,
  DRM bypass, CAPTCHA bypass, or private content).
- Acquisition limits and cooldowns are enforced; failed acquisitions are
  retried only after a cooldown with bounded exponential backoff.
- Video titles/descriptions are used only to rank candidates; they never
  enter the answer evidence context or are cited as evidence.
