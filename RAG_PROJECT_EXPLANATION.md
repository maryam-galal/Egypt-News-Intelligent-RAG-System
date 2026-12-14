# Egypt News RAG — Detailed Explanation (Presentation-Ready)

This document explains the RAG project end to end: purpose, architecture,
ingestion from multiple sources (database/Gold + public Telegram + YouTube), chunking,
embedding, hybrid retrieval, evidence-grounded answering, on-demand search,
and the quality-vs-recency tradeoffs the design makes. It is written so it can
be used directly as presentation material (slide outline and talking points
are given in Section 12).

All file references are relative to the repository root
(`E:\egypt-news-rag-phase1-updated\egypt-news-rag`).

---

## 1. Purpose and scope

Phase 1 of an Egypt-focused news retrieval-augmented (RAG) system. It combines:

- A PostgreSQL "Gold" archive of Egyptian newspaper articles (analyzed, with
  embeddings).
- Public Telegram channel posts from `t.me/s/<handle>` (analyzed with the same
  Gold pipeline, with optional Telethon MTProto discovery/backfill/streaming).
- YouTube evidence: public captions, permission-free transcripts, or
  audio-derived transcripts.
- A chatbot that answers questions in Arabic, cites only supporting
  evidence, and discloses uncertainty, disagreement, and missing coverage.

Scope rules (from `docs/PROJECT_EXPLANATION.md`):

- **Egypt is the collection scope.** Evidence is Egypt-relevant only when it
  ties to Egypt as (1) a location (Egypt or its governorates/regions as the
  subject of an event), (2) an Egyptian entity or institution (persons,
  organizations, bodies), or (3) an internationally significant impact of
  Egypt.
- Incidental Cairo mentions, an Egyptian publisher name, an Egyptian person
  mentioned in passing, an "Egypt"-related category, or the word "Egypt"
  alone are **not** sufficient.

The system is not a hosted service; it runs locally against PostgreSQL
(`egypt_news_gold`) with an Ollama-compatible endpoint for local
answer generation (Groq is used when `GROQ_API_KEY` is set).

---

## 2. The system at a glance

```
Newspaper sources                     Public Telegram channels
  (scraper -> transform ->             (t.me/s/<handle>, optional
   LLM analysis -> Gold JSON)          Telethon MTProto backfill/stream)
        |                                       |
        +-------------------+-------------------+
                            |
                            v
db_loader / telegram_collector (additive merge into PostgreSQL:
            analyzed_articles, entities, impacts, events, issues,
            alerts, clusters, digests; source_documents with
            source_type newspaper|telegram|youtube)
        |
        v
Postgres (egypt_news_gold)  <---- YouTube pipeline
  articles, source_documents, content_sources,
  document_transcripts, document_transcript_segments,
  document_permissions, ingestion_runs
        |
        v
sync_rag_chunks_and_embeddings()
  (src/rag_engine.py)
  -> article_chunks (chunk_type: article_summary, event_and_issues,
                     transcript_evidence) + embeddings (article_chunks.embedding)
        |
        v
Query (Arabic, normalized/routed by src/arabic_query.py,
     src/query_router.py, src/date_window.py)
        v
hybrid_retrieve()  (dual archive: public text — newspaper + Telegram —
                     and YouTube, separately retrieved then merged)
                     ->  _run_retrieval SQL
                     pre-ranking + hybrid fusion:
                     70% dense vector similarity + 30% lexical/metadata
                     (Cormack RRF, k=60) + precision re-ranking
        v
assess_evidence()  (rag_evidence_assessment.py: item quality,
                     location, date, coverage, sufficiency)
        v
Answer generation (Arabic LLM grounded on usable evidence,
citation validation [N], deterministic contracts for
identity / weather / fuel prices / gold prices)
        v
If evidence is insufficient:
  - newspaper on-demand discovery (Bing search, scoring, cap)
  - YouTube on-demand discovery (search, rank, bounded acquisition)
  then a MANDATORY second retrieval, reassessment, and answer.
```

Key policy hooks (from `docs/ARCHITECTURE.md`):

1. **Egypt is the collection scope.**
2. **Evidence gates the answer.** Retrieval relevance and answer-grade
   support are separate; an item is usable only if it passes quality,
   geographic, temporal, and evidence-coverage checks.
3. **Deterministic contracts** for recurring question shapes (identity,
   weather, fuel prices, gold prices) so the answer never invents numbers,
   persons, or "today" facts that the archive does not establish.
4. **On-demand YouTube discovery is consent-gated and bounded.** It runs
   only when archive evidence is insufficient, and always ends with a
   mandatory second retrieval before an answer is returned.

---

## 3. End-to-end RAG pipeline (the request path)

For a question:

1. **Normalize and route** the question (`src/arabic_query.py`,
   `src/query_router.py`). Arabic normalization, English-keyboard input
   conversion, intent classification, conversational follow-up
   resolution from conversation history, and date/timeframe parsing
   (`src/date_window.py`). Recurring shapes get deterministic contracts
   (identity, weather forecast, current fuel prices, gold prices).
2. **Retrieve** candidates from the archive using hybrid
   semantic/lexical search with configurable candidate pools,
   geographic and temporal filters, duplicate/syndication handling, and
   Egypt relevance guards (`hybrid_retrieve`, `src/rag_engine.py`).
3. **Assess** evidence (`assess_evidence` in `src/rag_evidence_assessment.py`):
   item quality, location, date agreement, entity/claim/subject coverage,
   absence handling, and sufficiency.
4. **Generate** the answer in Arabic using the local Ollama-compatible
   LLM endpoint (Groq fast path when configured), constrained by
   retrieved evidence, source dates, and YouTube timestamps. Deterministic
   contracts override generic generation where the contract applies.
5. **On-demand YouTube discovery** (only when archive evidence is
   insufficient): build an explainable query plan, search, rank/filter,
   acquire transcripts within bounds, index them, then run a **mandatory
   second retrieval** and reassess before answering. (See Section 9.)

The response includes cited source metadata: source names, titles,
published dates, supporting quotes (transcript excerpts for YouTube
items), and YouTube timestamps/URLs where the evidence is timed.

---

## 4. Data sources and ingestion

Three source families are ingested into the same PostgreSQL database and
then unified in the RAG layer: newspaper articles, public Telegram channel
posts, and YouTube transcript evidence.

### 4.1 Database / Gold path (newspaper)

Pipeline (`docs/DATA_FLOW.md`, Section 1):

1. `run_scraper.py` (or `src/scraper.py`) discovers configured
   newspaper sources (e.g. `config/sources.json`) and extracts
   article pages, writing Bronze/Silver files under `data/`.
2. `src/transform.py` cleans and normalizes articles into model input:
   Arabic text normalization (HTML unescape, tag stripping, zero-width
   removal, Arabic digit/month mapping), noise-line and footer
   removal, paragraph deduplication, short-text and duplicate-URL
   filtering, category inference, and a recency filter
   (`is_recent_article`, default max age 14 days).
3. `src/llm_analyzer.py` runs against a local Ollama-compatible
   endpoint (Qwen / multilingual paraphrase models; Groq when
   configured) to produce structured analysis: entities, country
   impact assessments, events (+ event locations), issues, story
   clusters, daily digest, high-impact alerts.
4. `src/gold_features.py` builds story clusters, daily digests, alerts,
   issues, and events from the analysis.
5. `src/db_loader.py` merges the Gold JSON into PostgreSQL
   (`egypt_news_gold`) as an **additive merge** (articles, entities,
   impacts, events, event locations, issues, alerts, clusters, digests,
   LLM failures, and RAG chunks/embeddings). The loader never runs
   `DELETE`, `TRUNCATE`, or `DROP`; idempotency is handled with
   advisory locks and `ON CONFLICT` upserts. A shared source identity is
   backfilled (`content_sources`, `source_documents`).

After loading, `sync_rag_chunks_and_embeddings()` (in `src/rag_engine.py`)
indexes chunk text with embeddings into the RAG tables.

### 4.2 Telegram path (public channels)

Public Telegram channels publish posts directly at
`https://t.me/s/<handle>`, so collection needs no Telegram account. The
pipeline is:

1. `src/telegram_collector.py` fetches the public preview page, parses the
   newest message blocks, requires a real `<time datetime>` value, skips
   short posts, and deduplicates by `canonical_url`.
2. Each post is analyzed with the same Gold analysis as a newspaper article
   (entities, impacts, events, event locations, issues).
3. The post is stored as one `analyzed_articles` row, one
   `source_documents` row with `source_type = 'telegram'`, and one
   `content_sources` row per channel.
4. The standard RAG sync builds `article_summary` and `event_and_issues`
   chunks and embeddings.

`src/telegram_mtproto.py` adds optional Telethon discovery, history
backfill, and real-time streaming when `TELEGRAM_API_ID` and
`TELEGRAM_API_HASH` are configured. `dags/telegram_news_dag.py` schedules a
bounded public collection pass every 15 minutes, staggered from the
newspaper scraper. Telegram posts are public text documents (like newspaper
articles), not transcript evidence, so no permission grant is required.
Migration `sql/migrations/011_telegram_sources.sql` adds `telegram` to the
source-type constraints and to the `eligible_gold_articles` /
`eligible_rag_articles` views. See `docs/TELEGRAM.md`.

### 4.3 YouTube path

Two non-network paths exist for metadata (see `docs/DATA_FLOW.md`,
Section 2):

- **Metadata-only collection** (`src/youtube_auto_collection.py`,
  `src/youtube_api_metadata.py`) stores channel/video metadata in
  per-channel JSON files under `data/youtube_api_metadata/`; expired
  metadata is removed after 30 days. It never fetches captions,
  transcripts, or media.
- **Public transcript acquisition** (`src/public_transcript_pipeline.py`)
  follows a priority chain: publisher transcript → public YouTube
  captions → public YouTube watch-page transcript UI (JSON3 or timed-text
  XML) → `yt-dlp` audio download + FFmpeg chunking + optional Cohere
  transcription (Cohere is disabled unless explicitly enabled with a
  real key).

Supporting modules:

- `src/youtube_source_discovery.py`, `src/youtube_keywords.py`: query
  building from topic/entity/location/intent with diagnostics.
- `src/youtube_registry_store.py`, `src/youtube_channel_scoring.py`:
  channel registry, reliability scoring, duplicate channel detection.
- `src/youtube_transcript_staging.py`: staging of acquired transcripts
  (sha256, validation status, quality report, segment count, usage
  review status).
- `src/youtube_gold_enrichment.py`: builds the gold input for YouTube
  items **exclusively from active `transcript_evidence` chunks**.

Acquisition state machine (`youtube_video_acquisitions.status`):
`metadata_only`, `transcript_available`, `transcription_required`,
`awaiting_media_permission`, `awaiting_processing_approval`,
`awaiting_usage_review`, `ready_for_rag`, `indexed`, `rejected`.

### 4.4 Multiple sources

- **Dual archive retrieval**: `hybrid_retrieve` runs one constrained
  retrieval for the public-text family (newspaper + Telegram) and one for
  YouTube, then merges the results with rebalancing
  (`_merge_dual_source_results`). A single SQL query over both families
  would let the much larger public-text corpus hide transcript evidence and
  could not prove both archives were searched.
- **YouTube contributes only transcript evidence** for answers: video
  titles/descriptions are used only to rank candidates, never as
  factual evidence.
- **On-demand discovery** fills gaps (Section 9).
- Source identity is unified via `source_documents` / `content_sources`
  and `SourceDocument.document_key` (source-scoped key, e.g.
  `newspaper:<url>`, `telegram:<post url>`, `youtube:<video id>`).

---

## 5. Chunking

Chunking is per source family.

### Newspaper articles

`_build_chunks_for_article_row` (in `src/rag_engine.py`) constructs 1 or 2
context-enriched semantic chunks from the LLM-analyzed fields:

- `chunk_index = 0`, `chunk_type = 'article_summary'`: header
  (`[المصدر: … | القسم: … | التاريخ: … | المحافظة: … | الكيانات: …]`),
  `العنوان: …`, `الملخص: …`, plus impact label/level/scope, rationale,
  and evidence when present.
- `chunk_index = 1`, `chunk_type = 'event_and_issues'`: event and
  issues details (headline, event, problems, expected outcome) when
  event/issue data exists.

An article is considered to have chunks only if it has an active
`article_summary` chunk whose `updated_at >= article.updated_at`.

### YouTube videos

For each transcript segment (from `document_transcripts` joined with
`document_transcript_segments`), one chunk is created:

- `chunk_index = 100 + sequence`, `chunk_type = 'transcript_evidence'`,
  `chunk_text` = `[start_ms-end_ms][discourse_role][speaker] text`.
- Only the active (latest) transcript version produces chunks; when a new
  transcript version is staged, the previous transcript chunks are
  deactivated.

### Upsert and embedding invalidation

Chunks are written with `INSERT ... ON CONFLICT (article_id, chunk_index)
DO UPDATE`. If the chunk text changed, the embedding is set to `NULL` so
the independent embedding stage re-embeds it.

---

## 6. Embedding

- `embed_texts_ollama(texts, model=DEFAULT_EMBED_MODEL, batch_size=32)`:
  calls the Ollama `/api/embed` endpoint with
  `{"model": ..., "input": batch, "keep_alive": "24h"}`; vectors are
  unit-normalized (`_normalize_vector`: L2 normalize, round to 6
  decimals). Default model: `paraphrase-multilingual` (override via
  `RAG_EMBED_MODEL`).
- Vectors are stored in `article_chunks.embedding` (a float array
  column). Retrieval similarity uses the dot product
  (`_dot_similarity`), since vectors are unit-normalized the cosine
  similarity equals the dot product.
- Single-text query embeddings are cached (`_QUERY_EMBED_CACHE`, max 256
  entries) for fast repeated questions.
- Stage independence in `sync_rag_chunks_and_embeddings()`:
  1. Persist chunks (stage 1, committed in batches).
  2. Independently backfill embeddings for active chunks whose
     embedding is `NULL` (stage 2, batches of 64). Only chunks that are
     eligible are embedded: non-YouTube chunks, or YouTube transcript
     chunks whose transcript has a valid permission grant or public
     provenance.

Embedding validity is checked per batch (non-empty, finite, equal
vector length); a failed batch stops the backfill and is counted as
failures.

---

## 7. Retrieval

`hybrid_retrieve(question, governorate, category, days, top_k=6,
candidate_limit=1500, target_date, source_types, date_from, date_to,
date_basis, ...)`:

### 7.1 Source handling

- Without a `source_types` restriction, retrieval runs one constrained
  retrieval for the public-text family (newspaper + Telegram) and one for
  YouTube, then merges the results (rebalancing, dedup). With
  `source_types=("newspaper",)`, the public-text family (newspaper +
  Telegram) is searched; with `("youtube",)`, only transcripts are searched.
- Explicit source requests from the question text are honored.

### 7.2 SQL candidate stage (per family)

The candidate query joins `article_chunks` → `eligible_rag_articles`,
left joins `source_documents` and `document_transcripts`. WHERE clauses
enforce (fail-closed):

- `ac.is_active = true`.
- YouTube rows only where the chunk is `transcript_evidence` with a
  linked transcript (titles/descriptions never count as evidence).
- Access rules: for YouTube, retrieve/display/aggregate require an
  authorized permission (with `retain` for embed-time operations) or a
  public transcript (permission_id is NULL with an allowed provenance).
- Source filter, governorate filter, domain keyword filter.
- Subject stems (with morphological variants; short Arabic stems use
  word-boundary regex so "وراق" does not match "أوراق").
- Historical anchor (day + month must appear in chunk/title for
  newspaper).
- ASCII marker stems (e.g. demo IDs) at article level.
- Date window (date basis defaults to `published_at`; alternatives:
  `event_date`, `discussion_date`). Time windows are resolved in
  Africa/Cairo and converted to RFC3339 UTC by `src/date_window.py`.

Ordering (SQL pre-ranking) prefers: governorate match > subject stem
match > topic match > category match > issue-bearing chunks > tsvector
rank (`ts_rank_cd`) > `published_at DESC`. The candidate LIMIT is
`max(60, candidate_limit)`.

### 7.3 Hybrid fusion (over the candidate rows)

The docstring states the design: **70% dense vector similarity + 30%
Arabic lexical & metadata boosts**.

Channels:

1. **Dense vector similarity**: dot product between the query embedding
   and the chunk embedding (0 if either is missing).
2. **Lexical token overlap**: `|q_tokens ∩ chunk_tokens| / |q_tokens|`.
3. **Metadata boosts**: governorate match +3, topic in text/title +4,
   source-name match +3, category match +2.

Fusion is Cormack **RRF with k=60**:
`score = Σ 1/(60 + rank_channel)` over the three channels.

Then **precision re-ranking at article level** combines
`base_rrf*10` with title/summary/chunk alignment, exact phrase match,
topic match, governorate match, tone/source bonuses, subject-stem match
bonuses (a missing stem match subtracts 100), location+claim co-occurrence
bonuses, and a YouTube reporting-quality factor.

top_k (default 6) controls the final per-family result size.
Strict subject integrity: if a subject was requested and no rows match,
retrieval returns empty (no relaxation into unrelated articles).

### 7.4 Date handling and recency

- Explicit/relative timeframes are parsed (`_extract_timeframe_days_and_date`,
  `_extract_target_date_from_question`): "today", "yesterday", weekdays,
  "day + month", ISO dates.
- A "today"/"yesterday" question gets a narrow window; an explicit
  target date gets exact-day matching, with a **one-day relaxation**
  only when the exact day has no rows (forecast/day-before edge case).
- Historical events (e.g. "ثورة 25 يناير") are treated as archive
  topics and excluded from current recency windows; they get their own
  day/month matching rules.

### 7.5 Egypt relevance and quality filters

Beyond the SQL filters, post-retrieval steps apply (in `_retrieve_pass`):
subject/governorate scoping, sports-biography scope, bare-person
identity scope, duplicate/syndication handling, finance-instrument and
foreign-institution noise filters, and YouTube evidence-only rules.
Items that fail the evidence assessment are dropped from the answer
even if retrieved.

---

## 8. Evidence assessment and the answer contract

`assess_evidence` (in `src/rag_evidence_assessment.py`) computes, per
retrieved item: item quality, location agreement, date agreement,
entity/claim/subject coverage, absence handling, and sufficiency.

Key principle: **non-empty retrieval is not sufficient evidence.**
Only "usable items" are answerable; the answer cites only those.

Answer contract (enforced by an Arabic system prompt plus deterministic
guards in `src/rag_engine.py`):

- Cite only information present in the retrieved context; never invent
  facts, numbers, persons, or "today" facts.
- Format: each claim starts with a reference number and source name,
  e.g. `[1] Source: summary. Facts as stated by the source.`
- Citations must point at usable retrieved items; hallucinated
  `[N]` markers are stripped/validated.
- Every YouTube excerpt is the speaker's/channel's words, not an
  independent fact; title/description metadata is never quoted.
- Numeric claims require source support (numeric evidence selection,
  speed/measurement validation).
- Negation is preserved; unsupported inferences are removed.
- Date handling: publication date vs event date are distinguished.
- Abstain with a clear "insufficient evidence" message when the
  archive does not establish the asked facts.
- Deterministic contracts for recurring shapes:
  - Identity questions (e.g. "من هو رئيس مصر؟") disclose ambiguity
    instead of inventing a biography.
  - Weather forecast questions: a nationwide Egyptian forecast is
    accepted only when the evidence establishes the Egyptian
    authority/region scope.
  - Current fuel price questions: require verified pump prices for
    both fuel types.
  - Gold price questions: hypothetical/forecast prices are excluded
    from reported figures; the cited quote contains the actual numbers.

Performance hooks in the answer path: an LRU response cache
(`RAGResponseCache`, maxsize 350, TTL 300 s) keyed by question +
governorate + category + source_types; cleared whenever chunks are
re-indexed.

---

## 9. On-demand search

On-demand discovery is **disabled by default**; it is enabled via env
(`.env.example`).

### 9.1 Newspaper on-demand

Triggered when the initial retrieval + evidence assessment is
insufficient. Flow (per `ON_DEMAND_ARTICLE_SEARCH_AND_SCORING_REPORT.md`
and `src/newspaper_on_demand_discovery.py`):

1. The API request path performs an initial RAG retrieval and evidence
   assessment before deciding whether to offer external discovery.
2. `src/newspaper_on_demand_discovery.py` handles candidate search,
   normalization, URL deduplication, source lookup, filtering and
   scoring, extraction, analysis, persistence/indexing, and discovery
   telemetry.
3. Candidate search uses search-engine queries built from the
   question's terms; allowed publisher domains are checked, and the
   five established publisher domains get a stable `+0.10` ranking
   bonus (a stable ordering signal, not an exclusion). Extracted
   articles must meet a minimum text length (default 180 characters);
   the acquisition cap defaults to two. Existing DB articles are
   reused (URL dedup).
4. After approved acquisition, the RAG request path performs another
   retrieval.

### 9.2 YouTube on-demand

Flow (per `docs/YOUTUBE_ON_DEMAND.md`):

1. **Retrieve** archive evidence.
2. **Assess** evidence sufficiency.
3. **Search** YouTube using queries derived from the question's topic,
   entities, location, and intent (formal and colloquial variants
   considered; the country word is not appended to topic phrases).
   Bounds: max 2 queries, max 10 results per query, max 10 candidates,
   min relevance 0.18, cooldowns/backoff (24h cooldown, bounded retry
   backoff).
4. **Rank/filter** candidates by relevance, publisher reliability,
   freshness, and language (with gaming/non-news filtering).
5. **Acquire/index** transcripts within `YOUTUBE_DISCOVERY_MAX_ACQUISITIONS`
   (default 2), with transcript priority: publisher transcript →
   public YouTube captions → public YouTube watch-page transcript UI →
   `yt-dlp` audio download + FFmpeg chunking + Cohere transcription
   (Cohere only when explicitly enabled with a real key).
6. **Mandatory second retrieval** over the archive including the newly
   indexed material.
7. **Reassess** evidence sufficiency and **answer** only if sufficient.

If the second retrieval is still insufficient, the response is an
honest no-answer with no evidence citations. Matching videos can still
be returned separately as metadata-only suggestions, labelled as not
used as evidence. Video titles/descriptions are used only to rank
candidates.

---

## 10. Quality vs recency tradeoffs

The design makes the following explicit trade-offs:

**Quality gates are hard requirements (fail-closed):**

- YouTube text operations require a permission grant with the right
  `allowed_operations` (core set: `retain`, `embed`, `retrieve`,
  `display`, `aggregate`; acquisition additionally needs
  `transcribe`/`analyze`). Public transcripts (permission_id is NULL
  with an allowed provenance) are answerable without a grant.
- Transcripts have validation status and quality reports; invalid or
  unvalidated transcripts are not indexed as evidence.
- Gold analysis is validated (`_is_evidence_grounded`,
  `_is_date_grounded`, confidence scoring) before it feeds chunks.
- Evidence assessment decides sufficiency; a retrieved but
  non-usable item is never cited.
- Chunks must be active; embeddings are required for the vector
  channel (chunks without embeddings still rank via lexical channels).

**Recency is a soft, query-dependent signal:**

- Silver ingestion drops articles older than 14 days
  (`is_recent_article`, default max age 14 days).
- Retrieval applies temporal windows per question: explicit dates,
  relative timeframes, "today/yesterday" narrow windows, one-day
  relaxation for exact target dates, and historical events excluded
  from current windows.
- YouTube candidate ranking uses a freshness score (configurable
  `YOUTUBE_DISCOVERY_FRESHNESS_DAYS`).

**"Pull from multiple sources regardless" is satisfied by:**

- Dual archive retrieval (the public-text family — newspaper + Telegram —
  and YouTube are always searched and merged), independent of source mix.
- On-demand discovery for gaps (newspaper web search; YouTube search).
- Quality, not source count, decides eligibility; the answer may cite
  multiple sources (e.g. a claim supported by both a newspaper article
  and a YouTube transcript) and must disclose disagreement.

In short: quality gates decide **whether** an item may be used as
evidence; recency decides **which** items are returned for
"latest/today"-style questions; the system does not trade one for
the other.

---

## 11. Performance characteristics (for hiring evaluation)

- **Response cache**: LRU, max 350 entries, TTL 300 s; key includes
  question + governorate + category + source_types.
- **Query embedding cache**: single-text queries cached (max 256).
- **Batched embedding**: stage-2 backfill processes chunks in batches
  of 64 (embedding calls use batch_size 32); vectors unit-normalized.
- **SQL pre-ranking** bounds the candidate pool before Python fusion
  (LIMIT `max(60, candidate_limit)`, default candidate_limit 1500);
  GIN tsvector index on `chunk_text`.
- **Stage independence**: chunks are persisted (stage 1) and
  embeddings backfilled (stage 2) independently; changed chunk text
  invalidates only that chunk's embedding.
- **Idempotency**: `ON CONFLICT` upserts; advisory locks for
  concurrent loads; no deletes/truncates in the loader.
- **Traces**: `src/rag_trace.py` records structured retrieval traces
  (attempts, stage counts) without secrets.
- **On-demand bounds**: query/candidate/acquisition limits and
  cooldowns keep external calls bounded.

Reported verification (from repo reports): the full test suite is
recorded as 635 passed, 16 skipped; focused suites cover adaptive
discovery and historical questions, newspaper on-demand scoring,
end-to-end search workflow, retrieval quality gaps, evidence
assessment, RRF retrieval, mixed-source marker matching, transcript
ingestion, timestamp alignment, and the deterministic contracts
(identity, weather, fuel prices, gold prices).

---

## 12. Presentation guide (slide outline and talking points)

Suggested slide deck (each slide maps to a section above):

1. **Title / purpose** — Egypt-focused news RAG; evidence-grounded
   Arabic chatbot over a Gold archive + YouTube evidence.
2. **Architecture diagram** — ingestion (newspaper Gold path, YouTube
   path) → PostgreSQL → chunking + embeddings → hybrid retrieval →
   evidence assessment → grounded answer; on-demand loops.
3. **Data sources** — database/Gold path (scrape → transform → LLM →
   Gold JSON → db_loader) vs YouTube path (registry/scoring → API
   metadata → transcript priority chain → staging/validation →
   indexing); unified source identity; dual archive retrieval.
4. **Chunking** — newspaper: `article_summary` (index 0) +
   `event_and_issues` (index 1); YouTube: one `transcript_evidence`
   chunk per transcript segment (index 100+sequence, with ms ranges
   and discourse roles).
5. **Embedding** — model (paraphrase-multilingual), batching (32),
   unit normalization, storage in `article_chunks.embedding`;
   stage-independent chunk/embedding sync; changed chunk text →
   embedding invalidation.
6. **Retrieval mechanics** — SQL pre-ranking (stems, ts_rank,
   metadata, date windows) → hybrid fusion (70% dense + 30%
   lexical/metadata) → Cormack RRF (k=60) → precision re-ranking at
   article level; dual archive; strict subject integrity.
7. **Evidence and answer contract** — evidence assessment,
   usable items only, citation validation, abstention, negation
   preservation, deterministic contracts (identity, weather, fuel,
   gold).
8. **On-demand search** — newspaper (Bing search, scoring, cap) and
   YouTube (query plan, bounded search, rank, bounded acquisition,
   mandatory second retrieval, reassessment).
9. **Quality vs recency** — decision table: quality gates (hard) vs
   recency (query-dependent); multiple sources searched regardless;
   quality decides eligibility, recency decides ordering/windowing.
10. **Performance evidence** — caches (response LRU 350/300s, query
   embed cache), batched embedding, SQL pre-ranking bounds, stage
   independence, traces; test/acceptance results.

Talking points that matter for a hiring evaluation:

- "Retrieval relevance and answer-grade support are separate" — the
  system assesses evidence sufficiency before answering.
- "YouTube titles are never evidence" — only transcript text is.
- "We search both archives regardless of source" — dual archive
  retrieval with rebalancing, plus on-demand discovery for gaps.
- "Quality gates are fail-closed; recency is a soft, per-query signal."
- "Every answer is citation-checked against usable retrieved items;
  unsupported numbers, negation, and missing coverage are disclosed."

---

## Key files map

- Pipeline/orchestration: `src/rag_engine.py` (`hybrid_retrieve`,
  `sync_rag_chunks_and_embeddings`, `embed_texts_ollama`, answer path),
  `src/db_loader.py`, `src/scraper.py`, `src/transform.py`,
  `src/llm_analyzer.py`, `src/gold_features.py`.
- Query handling: `src/arabic_query.py`, `src/query_router.py`,
  `src/date_window.py`, `src/rag_evidence_assessment.py`, `src/rag_trace.py`.
- Telegram: `src/telegram_collector.py`, `src/telegram_mtproto.py`,
  `dags/telegram_news_dag.py`, `sql/migrations/011_telegram_sources.sql`,
  `docs/TELEGRAM.md`.
- YouTube: `src/youtube_auto_collection.py`, `src/youtube_api_metadata.py`,
  `src/youtube_registry_store.py`, `src/youtube_channel_scoring.py`,
  `src/youtube_source_discovery.py`, `src/youtube_on_demand_discovery.py`,
  `src/youtube_public_transcript.py`, `src/youtube_transcript_staging.py`,
  `src/youtube_gold_enrichment.py`, `src/youtube_consent.py`.
- Transcripts: `src/public_transcript_pipeline.py`,
  `src/transcript_acquisition_runner.py`, `src/transcript_ingestion.py`,
  `src/transcript_validation.py`, `src/authorized_transcript_pipeline.py`.
- Contracts: `src/documents.py` (source/permission/document contracts),
  SQL migrations under `sql/migrations/`.
- Docs: `docs/ARCHITECTURE.md`, `docs/DATA_FLOW.md`, `docs/PROJECT_EXPLANATION.md`,
  `docs/YOUTUBE_ON_DEMAND.md`, `docs/DATABASE.md`, `docs/KNOWN_LIMITATIONS.md`.
