# YouTube channel research registry

The `youtube_channel_registry` table is for human-reviewed research about channel identity, organization, ownership, language, coverage, activity, topics, evidence, and the requested shortlist ranking. It is distinct from `source_documents` and is **not a YouTube API data cache**. No videos, captions, statistics, comments, or derived analytics belong in this registry.

Migration `003_youtube_channel_registry.sql` is additive. It creates the registry and its evidence table; it does not backfill, update, or delete rows in the approved Gold model. It has only been applied to the disposable PostgreSQL test database during this implementation.

## Review rules

- New channels default to `verification_status='candidate'`, `ownership_evidence_status='unknown'`, and `api_ingestion_enabled=false`.
- Set `identity_verified` only after an official organization-controlled link or other independently reliable evidence establishes the exact account. Record the evidence URL and method in `youtube_channel_registry_evidence`.
- Keep organization country separate from geographic reporting coverage. Do not infer one from the other.
- Use `verified`, `reported`, and `unknown` ownership statuses literally. Similar names and branding do not establish common ownership.
- Do not treat ownership as a proxy for reliability. Independent journalists and local creators can be candidates without publisher affiliation.
- The original `ranking_score` and `ownership_credibility_score` columns are legacy research fields. Do not use the old formula as the final Core 50 selection algorithm.
- Proposed Core 50 scoring is documented in `youtube_source_discovery_architecture.md`; it uses independently assessed editorial evidence, not YouTube API metrics. Missing evidence must remain visible and should prevent a final rank until minimum evidence coverage is met.
- Identity, affiliation, reliability, and transcript rights are separate assessments. `api_ingestion_enabled` is not a transcript licence and does not grant permission to retain, analyze, embed, retrieve, display, or aggregate content.
- Do not toggle `api_ingestion_enabled` or use the registry as authorization. API access, content licenses, permissions, and policy obligations are separate gates.

## Apply and test

Apply the migration only after selecting an explicitly disposable database and confirming its database name. The integration test is hard-coded to `egypt_news_gold_loader_test` on `127.0.0.1:55440`; it never reads `.env`. Run:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_db_loader_safe -v
```

No YouTube API calls, page scraping, video/audio/caption downloads, transcript processing, or API-data aggregation are implemented by this registry.
