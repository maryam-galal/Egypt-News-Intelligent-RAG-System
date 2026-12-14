# Database

The system uses a PostgreSQL database (default name `egypt_news_gold`).
Connection settings come from `.env` (`GOLD_DB_HOST`, `GOLD_DB_PORT`,
`GOLD_DB_NAME`, `GOLD_DB_USER`, `GOLD_DB_PASSWORD`) or, for the loader,
explicit arguments.

## Schema files

- `sql/gold_schema.sql` — base Gold/RAG schema.
- `sql/youtube_auto_schema.sql`, `sql/register_initial_youtube_channels.sql`
- `sql/migrations/000_article_chunks_compat.sql`
- `sql/migrations/001_source_documents.sql`
- `sql/migrations/002_llm_failure_identity.sql`
- `sql/migrations/003_youtube_channel_registry.sql`
- `sql/migrations/004_authorized_transcripts.sql`
- `sql/migrations/005_rag_conversation_limits.sql`
- `sql/migrations/005_unified_temporal_safety.sql`
- `sql/migrations/006_public_youtube_transcript_ui.sql`
- `sql/migrations/007_youtube_channel_acquisition.sql`
- `sql/migrations/008_youtube_transcript_acquisition.sql`
- `sql/migrations/009_public_transcript_acquisition.sql`
- `sql/migrations/010_schema_consistency_and_safety.sql`
- `sql/migrations/011_telegram_sources.sql`

## Main tables (Gold/RAG)

- `analyzed_articles` — canonical news articles (`canonical_url UNIQUE`).
- `article_chunks` — RAG chunk text plus `embedding` (float4[]); chunk
  identity is `(article_id, chunk_index)`.
- `rag_documents` — document-level RAG rows with embeddings and metadata
  (source type, sector, governorate, severity, category, date).
- `article_entities`, `country_impact_assessments`, `article_events`,
  `event_locations`, `article_issues`, `high_impact_alerts`,
  `story_clusters`, `story_cluster_articles`, `daily_digests`,
  `llm_failures`.
- Transcript/acquisition tables added by the public transcript
  migrations: `source_documents`, `document_transcripts`,
  `document_transcript_segments`, and related acquisition tables.

## Loader rules (src/db_loader.py)

- Additive merge only; no `DELETE`, `TRUNCATE`, or `DROP`.
- `canonical_url` identifies an article; populated incoming fields may
  update it, absent fields preserve stored values.
- Gold rows commit in one transaction; the RAG chunk/embedding sync runs
  afterward against the same explicit database config.
- A PostgreSQL transaction-level advisory lock serializes concurrent
  loader runs.
- The loader refuses database names that do not contain `test` or
  `disposable` unless an explicit connection object is supplied.

## Disposability

The persistence adapter refuses database names that do not contain
`test` or `disposable`. Rehearse loads on a disposable database before
using a shared development database.

For the local integration tests, a disposable database named
`egypt_news_rag_public_test` is used (see
[docs/SETUP.md](SETUP.md)).
