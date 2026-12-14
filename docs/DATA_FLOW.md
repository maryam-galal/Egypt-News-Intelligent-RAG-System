# Data flow

This document describes the end-to-end data flow of the system: how
newspaper, public Telegram, and YouTube evidence enter the archive, how
retrieval and evidence assessment work, and how on-demand YouTube discovery
is triggered.

## 1. Newspaper ingestion (Bronze/Silver → Gold → RAG)

1. `run_scraper.py` (or `src/scraper.py`) discovers configured newspaper
   sources and extracts article pages, writing Bronze/Silver files under
   `data/`.
2. `src/transform.py` cleans and normalizes articles into model input.
3. `src/llm_analyzer.py` runs against a local Ollama-compatible endpoint
   (Qwen / multilingual paraphrase models) to produce structured analysis
   (entities, impacts, events, locations, issues, clusters, digests,
   alerts).
4. `src/gold_features.py` builds story clusters, daily digests, alerts,
   issues, and events from the analysis.
5. `src/db_loader.py` merges the Gold JSON into PostgreSQL
   (`egypt_news_gold`) as an additive merge: articles, entities,
   impacts, events, event locations, issues, alerts, clusters, digests,
   LLM failures, and RAG chunks/embeddings.
6. `sync_rag_chunks_and_embeddings()` (in `src/rag_engine.py`) indexes
   chunk text with embeddings into the RAG tables.

The loader never runs `DELETE`, `TRUNCATE`, or `DROP`.

## 2. Telegram ingestion (public channels)

1. `src/telegram_collector.py` reads each configured public channel page
   (`https://t.me/s/<handle>`), parses the newest message blocks, and skips
   posts that already exist by `canonical_url`. Optional Telethon MTProto
   helpers in `src/telegram_mtproto.py` can discover channels, backfill
   history, or stream new posts when credentials are configured.
2. Each post receives the same Gold analysis as a newspaper article
   (entities, impacts, events, locations, issues) and one
   `analyzed_articles` row.
3. `_upsert_source_document` stores one `source_documents` row with
   `source_type = 'telegram'` and one `content_sources` row per channel.
4. The standard `sync_rag_chunks_and_embeddings()` builds
   `article_summary` / `event_and_issues` chunks and embeddings.
5. `sql/migrations/011_telegram_sources.sql` includes Telegram in the
   `eligible_gold_articles` and `eligible_rag_articles` views. No transcript
   permission grant is required because a channel post is published directly
   by the channel, like a newspaper article.

`dags/telegram_news_dag.py` schedules a bounded collection pass every 15
minutes, staggered from the newspaper scraper. See
[docs/TELEGRAM.md](TELEGRAM.md).

## 3. YouTube evidence ingestion

Two non-network paths exist:

- **Metadata-only collection** (`src/youtube_auto_collection.py`,
  `src/youtube_api_metadata.py`) stores channel/video metadata in
  per-channel JSON files under `data/youtube_api_metadata/` (expired
  metadata is removed after 30 days). It never fetches captions,
  transcripts, or media.
- **Public transcript acquisition** (`src/public_transcript_pipeline.py`)
  follows the priority chain: publisher transcript → public YouTube
  captions → public YouTube watch-page transcript UI → `yt-dlp` audio
  download + FFmpeg chunking + Cohere transcription (optional; disabled
  without explicit configuration).

## 4. Retrieval and answer generation

For a question:

1. Normalize and route the question (`src/arabic_query.py`,
   `src/query_router.py`), resolve follow-ups from conversation history.
2. `hybrid_retrieve` gathers candidates from the public-text family
   (newspaper + Telegram) and YouTube evidence using configurable candidate
   pools, hybrid semantic/lexical
   scoring, geographic and temporal filters, duplicate/syndication
   handling, and Egypt relevance guards.
3. `assess_evidence` (in `src/rag_evidence_assessment.py`) computes item
   quality, location, date agreement, and entity/claim/subject coverage,
   and decides sufficiency.
4. The answer is generated in Arabic from the usable evidence. Deterministic
   contracts (identity, weather forecast, current fuel prices, gold
   prices) produce evidence-grounded answers for those question shapes.
5. The response includes cited source metadata: source names, titles,
   published dates, supporting quotes (transcript excerpts for YouTube
   items), and YouTube timestamps/URLs where the evidence is timed.

## 5. On-demand YouTube discovery (only when archive evidence is insufficient)

1. Build an explainable query plan from the question's topic, entities,
   location, and intent (formal and colloquial variants are considered;
   the word "Egypt"/"مصر" is not appended to generated topic phrases).
2. Search YouTube (bounded by
   `YOUTUBE_DISCOVERY_MAX_QUERIES`, `YOUTUBE_DISCOVERY_MAX_RESULTS_PER_QUERY`,
   `YOUTUBE_DISCOVERY_MAX_CANDIDATES`).
3. Rank and filter candidates (relevance, publisher reliability, freshness,
   language).
4. Acquire transcripts within `YOUTUBE_DISCOVERY_MAX_ACQUISITIONS`
   (publisher/public captions first; `yt-dlp` audio + FFmpeg + Cohere only
   when explicitly enabled).
5. **Mandatory second retrieval** over the archive including the newly
   indexed material.
6. Reassess evidence sufficiency; answer only if sufficient.

See [docs/YOUTUBE_ON_DEMAND.md](YOUTUBE_ON_DEMAND.md) for bounds and
diagnostics.

## 6. Persistence of derived knowledge

Conversations, discovery approvals, and acquisition jobs are stored in the
same PostgreSQL database (see [docs/DATABASE.md](DATABASE.md)).
