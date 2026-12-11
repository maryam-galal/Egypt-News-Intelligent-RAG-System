# Egypt News RAG — technical documentation

**Repository inspection snapshot:** 10 December 2026. This document records inspected code, test results, and a read-only production database snapshot from this session. Live service health is not inferred.

## 1. Overview and stack

The project collects Egyptian news, stores analyzed newspaper content in PostgreSQL, indexes text chunks and embeddings for retrieval, and exposes a FastAPI chat/API plus a browser UI. The inspected stack includes Python, FastAPI/Uvicorn, PostgreSQL/psycopg2, Airflow, Docker Compose, Ollama-compatible LLM and embedding endpoints, a JavaScript frontend, `youtube-transcript-api`, `yt-dlp`, FFmpeg support, and optional Cohere audio transcription.

## 2. Overall architecture

```mermaid
flowchart LR
  Feeds[Publisher feeds and pages] --> Scrape[Scrapers and transforms]
  Scrape --> Analyze[LLM analysis]
  Analyze --> Gold[(PostgreSQL Gold tables)]
  Gold --> Index[Chunk and embedding sync]
  Captions[Public publisher / YouTube captions] --> Transcript[Transcript acquisition]
  Audio[Public audio] --> Cohere[Cohere fallback, opt-in]
  Cohere --> Transcript
  Transcript --> Gold
  Browser[Web UI] --> API[FastAPI]
  API --> Route[Arabic normalization and query routing]
  Route --> Retrieve[Hybrid retrieval and evidence assessment]
  Retrieve --> Gold
  Retrieve --> Answer[Grounded answer and citations]
  Answer --> Browser
  Airflow[Airflow DAGs] --> Scrape
```

## 3. Newspaper extraction and scheduled workflow

The enabled newspaper sources and fetch settings are in `config/sources.json` (Youm7, Masrawy, AlMasryAlYoum, Shorouk, Cairo24). Scraping and transformation modules are under `src/`; DAG definitions are in `dags/egypt_news_scraping_dag.py` and `dags/egypt_news_youtube_dag.py`. The repository also documents a direct/manual workflow in `docs/manual_workflow.md`. Newspaper articles are canonicalized, stored/analyzed, then made eligible for RAG when the relevant analysis and chunk records are available. Exact per-publisher live health was not checked in this session.

```mermaid
flowchart LR
  Sources[Registered newspaper sources] --> Discover[Resolve and discover]
  Discover --> Extract[Fetch and extract]
  Extract --> Clean[Normalize and deduplicate]
  Clean --> Analyze[Analyze and validate]
  Analyze --> Persist[(PostgreSQL)]
  Persist --> Chunks[Chunk and embed]
```

## 4. On-demand newspaper discovery

`api/app.py` runs retrieval and evidence assessment first. `src/newspaper_on_demand_discovery.py` then implements consent-gated candidate discovery, canonical URL deduplication, configurable domain restrictions, extraction, analysis, indexing, and subsequent retrieval. The scheduled pipeline is independent. Candidate results reuse the existing `+0.10` publisher bonus for five configured Egyptian publishers; subject relevance and requested date bounds are gates. Live candidate counts were not gathered.

```mermaid
flowchart TD
  Q[Question] --> R[Existing retrieval]
  R --> S{Evidence sufficient?}
  S -- yes --> A[Answer with citations]
  S -- no --> C{Consent policy}
  C -- declined --> N[Abstain; no acquisition]
  C -- approved --> D[Discover and score candidates]
  D --> F[Fetch, validate, analyze]
  F --> I[Index suitable articles]
  I --> R2[Mandatory second retrieval]
  R2 --> E[Reassess evidence]
  E --> A
```

## 5. YouTube discovery, registry, and transcript acquisition

Registry code is in `src/youtube_registry_store.py`, `src/youtube_channel_scoring.py`, and `src/youtube_registry_seed.py`. A read-only snapshot of `egypt_news_gold` found two `identity_verified` registry rows, both with API ingestion disabled. The database lacks the newer `verification_tier` field and `youtube_source_policies` table, so current registry quality ranking is not fully deployed there. On-demand configuration is in `src/youtube_on_demand_config.py`; the sample setting `YOUTUBE_ON_DEMAND_ENABLED=false` and the Airflow Compose default are both off. The configured bounds are two queries, ten results per query, ten distinct candidates, and two new transcript acquisitions per question. These are configuration defaults and may be overridden explicitly.

The acquisition pipeline is `src/public_transcript_pipeline.py`. It prefers publisher transcript sources and public YouTube caption routes, and can use Cohere only as an explicitly enabled audio fallback. A compatibility `allow_local_whisper` argument is retained but cannot enable Whisper in the public workflow. `src/local_whisper_transcription.py` remains a standalone legacy module and is not used as this fallback.

```mermaid
flowchart TD
  Existing[Existing indexed transcript retrieval] --> Enough{Sufficient?}
  Enough -- yes --> Answer[Answer from transcript evidence]
  Enough -- no --> Consent{Explicit approval required?}
  Consent -- no approval --> Stop[No external acquisition]
  Consent -- approved --> Search[Bounded candidate search and scoring]
  Search --> Reuse{Transcript already indexed?}
  Reuse -- yes --> Reindex[Reuse existing transcript]
  Reuse -- no --> Publisher[Publisher transcript]
  Publisher --> Captions[Public YouTube captions]
  Captions --> Cohere[Cohere public-audio fallback, opt-in]
  Cohere --> Store[(Persist transcript, provenance, timestamps)]
  Reindex --> Store
  Store --> Index[Index transcript chunks]
  Index --> Second[Second retrieval and evidence assessment]
  Second --> Answer
```

## 6. Airflow and Docker

Compose files are `docker-compose.yaml` and `docker-compose.airflow.yaml`; image definitions are `Dockerfile.api` and `Dockerfile.airflow`. The Airflow configuration describes a CeleryExecutor deployment with PostgreSQL metadata, Redis, API server, scheduler, and workers. The legacy compose file describes a LocalExecutor setup. Compose configuration rendered in this session, but no Docker daemon was available, so container health, scheduling, logs, and task execution were not verified.

```mermaid
flowchart LR
  Scheduler[Airflow scheduler] --> Worker[Celery worker / local tasks]
  Worker --> DAG[News and YouTube DAG tasks]
  Scheduler --> Meta[(Airflow PostgreSQL metadata)]
  Worker --> Gold[(Project PostgreSQL)]
  Worker --> Ollama[Ollama-compatible endpoint]
```

## 7. Database schema and migrations

The base Gold schema is in `sql/gold_schema.sql`; versioned migrations are under `sql/migrations/`. Core groups include `analyzed_articles`, `article_chunks`, entities, impact assessments, events/locations/issues, clusters, digests and alerts. Shared provenance migrations introduce `content_sources`, `source_documents`, `document_permissions`, `ingestion_runs`, transcript and transcript-segment tables. YouTube migrations add channel registry, scoring evidence, source policies, acquisition runs/events and transcript staging. Conversation persistence uses `rag_conversations` and `rag_conversation_requests`.

```mermaid
erDiagram
  CONTENT_SOURCES ||--o{ SOURCE_DOCUMENTS : identifies
  SOURCE_DOCUMENTS ||--o{ DOCUMENT_PERMISSIONS : governs
  SOURCE_DOCUMENTS ||--o{ DOCUMENT_TRANSCRIPTS : has
  DOCUMENT_TRANSCRIPTS ||--o{ DOCUMENT_TRANSCRIPT_SEGMENTS : contains
  SOURCE_DOCUMENTS ||--o| ANALYZED_ARTICLES : newspaper_record
  ANALYZED_ARTICLES ||--o{ ARTICLE_CHUNKS : indexes
  DOCUMENT_TRANSCRIPTS ||--o{ ARTICLE_CHUNKS : transcript_chunks
  ANALYZED_ARTICLES ||--o{ ARTICLE_ENTITIES : extracts
  ANALYZED_ARTICLES ||--o{ ARTICLE_EVENTS : describes
```

Migrations must be reviewed and applied to an explicitly selected database. This session did not apply any migration. Never point test integration commands at the production database; repository transcript integration tests guard the database name `egypt_news_rag_public_test`.

## 8. RAG request lifecycle

Arabic normalization and intent/query extraction are in `src/arabic_query.py`; this includes conservative keyboard-layout conversion, diacritic/tatweel and letter-elongation handling, punctuation cleanup, and price-context correction for colloquial `الدهب`. Explicit follow-up corrections such as `أقصد` are preserved by `src/query_router.py` without silently replacing the user's corrected name. RAG retrieval, scoring, generation, citations, extractive fallback, and output validation are in `src/rag_engine.py`; evidence sufficiency and relevance gates are in `src/rag_evidence_assessment.py`.

Verified settings in code: embedding model default `paraphrase-multilingual`; vector/lexical weights 0.70/0.30; SQL candidate pool 1500; 768 dimensions are documented by README. Publication date interpretation uses `Africa/Cairo`. Extractive quote limit defaults to 420 characters and is clamped to 120–2000 through `RAG_EXTRACTIVE_QUOTE_MAX_CHARS`. Conversation question limit is four (`api/chat_sessions.py`). Exact chunk size/overlap defaults vary by ingestion path and are not summarized as one value.

```mermaid
flowchart TD
  UI[Web question] --> API[FastAPI]
  API --> Normalize[Normalize Arabic / keyboard errors]
  Normalize --> Route[Route intent, topic, place, dates, context]
  Route --> Retrieve[SQL lexical candidates + vector similarity]
  Retrieve --> Assess[Filter relevance, geography, time, evidence]
  Assess -->|insufficient| Consent[Consent-gated discovery if eligible]
  Consent --> Retrieve2[Second retrieval]
  Assess -->|sufficient| Generate[Grounded generation]
  Retrieve2 --> Assess2[Reassess evidence]
  Assess2 --> Generate
  Generate --> Validate[Validate claims and citations]
  Validate -->|LLM unavailable| Fallback[Verbatim extractive fallback]
  Validate --> UI
  Fallback --> UI
```

```mermaid
flowchart LR
  Ask[Insufficient evidence] --> AskConsent[Ask user approval]
  AskConsent -->|decline| None[No external discovery]
  AskConsent -->|approve| Discover[Bounded discovery]
  Discover --> Acquire[Acquire suitable records]
  Acquire --> Retrieve[Second retrieval]
```

## 9. Evidence, generation, and citations

`rag_evidence_assessment.py` assesses supporting material, including person identification, domain and geography. YouTube factual evidence comes from transcript chunks, not title or description metadata. Source records preserve publisher/channel, URL/video ID, publication date, transcript provenance, and segment offsets where available. `_safe_sentence_trim` in `src/rag_engine.py` preserves full sentence boundaries when possible, supports Arabic and English sentence punctuation, and does not reconstruct missing text.

## 10. API and frontend

FastAPI is constructed in `api/app.py`; health routes are `/health` and `/api/health`. Main chat routes are `POST /api/rag/ask`, `POST /api/rag/ask/stream`, and conversation creation/read at `/api/rag/conversations`. Consent routes are `POST /api/rag/discovery/approve`, `POST /api/rag/discovery/decline`, and `GET /api/rag/discovery/status`. Transcript routes include `GET /api/youtube/registry`, `POST /api/youtube/acquisition/{video_id}/acquire`, and `GET /api/youtube/acquisition/{video_id}/status` and `/transcript`. Conversation storage and the four-question limit are implemented in `api/chat_sessions.py`. Static UI assets are under `web/`, principally `index.html`, `styles.css`, and `app.js`. Seven Node frontend test scripts passed in this session. Browser-level rendering was not performed.

## 11. Windows development commands

From the project directory, prepare a local `.env` from `.env.example`, set credentials locally, and use the existing environment:

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
docker compose -f docker-compose.airflow.yaml config --quiet
docker compose -f docker-compose.airflow.yaml up -d
```

The final `up` command was not run in this session. Review Compose defaults, secrets, volume mappings, and database target before deployment. Do not use `down -v`. Apply migrations individually only after validating the target database and rehearsing against a disposable copy.

## 12. Verification and limitations

Current verification is recorded in `FULL_SYSTEM_TEST_REPORT.md`. Python unittest discovery passed 636 tests, skipped 16, and had no failures. All seven JavaScript suites passed. Compose YAML rendered, but Docker services could not be reached. A 21-case local-Ollama corpus snapshot is documented; a future-dated gold-price issue was guarded and spot-checked. The full 22-question matrix, live Cohere, and browser UI verification remain unperformed. The production registry is on a legacy schema with two verified rows and no ingestion enabled. The repository copy has no `.git` directory, so tracked secret/history readiness cannot be established.
