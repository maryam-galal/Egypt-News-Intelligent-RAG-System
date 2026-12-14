<div align="center">

# رادار أخبار مصر · Egypt News Radar

**Arabic-first, evidence-grounded RAG for Egyptian news intelligence.**

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15%2B-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20%7C%20Qwen-FF6B35)](https://ollama.com/)
[![Tests](https://img.shields.io/badge/tests-697%20passed%20%7C%2016%20skipped-2ea043)](#testing)
[![Status](https://img.shields.io/badge/status-phase%201-blueviolet)](#project-status)

[Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Quick start](#quick-start) · [API](#api-reference) · [Testing](#testing) · [Documentation](#documentation)

</div>

---

> **Phase 1 · local-first reference implementation.** The system runs against a
> PostgreSQL archive and a local Ollama-compatible model. It is not a hosted
> service and has not been hardened for production traffic.

نظام استرجاع وتوليد عربي مبني على الأدلة، يجمع الأخبار المصرية من الصحف
المصرية وقنوات تليجرام العامة ونصوص يوتيوب، ولا يجيب إلا مما يثبته الأرشيف.

## Overview

**Egypt News Radar** turns a stream of Egyptian news into a queryable,
evidence-grounded intelligence archive. It collects newspaper articles, public
Telegram channel posts, and public YouTube evidence; analyzes them into a
PostgreSQL "Gold" layer; indexes chunks and embeddings; and answers Arabic
questions with citations, dates, and explicit uncertainty.

The design goal is not to produce fluent answers at any cost. It is to produce
answers that can be **traced back to evidence** — and to abstain when the
archive cannot support the question.

### At a glance

| Dimension | What this repository contains |
| --- | --- |
| Collection scope | Egypt as a location, an Egyptian entity/institution, or an internationally significant Egyptian impact |
| Sources | 5 Egyptian newspapers, 25 configured public Telegram channels, public YouTube evidence |
| Pipeline | scrape/fetch → normalize → LLM analysis → Gold archive → chunk + embed → retrieve → assess → answer |
| Answer contract | Arabic, cited, dated, uncertainty-aware, and willing to abstain |
| Interfaces | FastAPI + Server-Sent Events, 8-workspace Arabic RTL dashboard, 3D globe, chat panel |
| Storage | PostgreSQL database `egypt_news_gold` |
| Orchestration | Direct Python runners by default; optional Airflow DAGs and Docker Compose |
| Verification | 697 standard-library tests passed with 16 skipped in the reference run; seven Node frontend suites; local browser/API checks |

### Why this is not "just another RAG demo"

1. **Evidence gates the answer.** Retrieval relevance and answer-grade support
   are separate checks. An item is usable only after quality, geographic,
   temporal, and coverage validation; the answer cites only usable items.
2. **Egypt relevance is a scope rule, not a keyword.** A passing mention of
   Cairo, an Egyptian publisher name, or the word "مصر" is not enough. See
   [docs/PROJECT_EXPLANATION.md](docs/PROJECT_EXPLANATION.md).
3. **Recurring high-risk facts use deterministic contracts.** Identity,
   weather-forecast, fuel-price, and gold-price questions have explicit
   evidence rules so the model cannot invent numbers, people, or "today" facts.
4. **External discovery is consent-gated and bounded.** YouTube discovery runs
   only when archive evidence is insufficient, only after explicit approval, and
   always ends with a mandatory second retrieval before answering.
5. **The pipeline is additive and local-first.** The Gold loader never runs
   `DELETE`, `TRUNCATE`, or `DROP`; credentials stay in `.env`; paid Cohere
   transcription is off unless explicitly enabled.

## Features

### Multi-source collection

| Source | Collection modes | What enters the archive |
| --- | --- | --- |
| **Newspapers** | RSS and HTML discovery for Youm7, Masrawy, AlMasryAlYoum, Shorouk, and Cairo24 | Cleaned article text, structured Gold analysis, entities, impacts, events, issues, alerts, clusters, digest |
| **Telegram** | Public `t.me/s/<handle>` pages by default; optional Telethon MTProto discovery/backfill/streaming | The same Gold analysis as a newspaper article; public channel posts are treated as published public text |
| **YouTube** | Metadata-only collection via YouTube Data API; public publisher transcripts; YouTube captions; public watch-page transcript UI; optional `yt-dlp` + FFmpeg + Cohere audio fallback | Transcript chunks with provenance and timestamps, indexed for retrieval |

Newspaper and Telegram documents form the **public-text retrieval family**.
YouTube transcript evidence is retrieved separately and merged, so a question
can use both families without treating video titles or descriptions as factual
evidence.

### Retrieval and answering

- **Hybrid retrieval**: vector similarity plus lexical scoring. The current
  defaults are `0.70` vector / `0.30` lexical with a candidate pool of `1500`.
- **Geographic and temporal filters**: governorate/category filters, Cairo-local
  date windows, freshness handling, and explicit date presets.
- **Duplicate and syndication handling**: the same story across outlets or
  videos is deduplicated or corroborated instead of being counted repeatedly.
- **Evidence assessment**: item quality, location agreement, date agreement,
  entity/claim/subject coverage, absence handling, and sufficiency.
- **Grounded generation**: Arabic answers cite source names, titles, dates, and
  YouTube timestamps where the evidence is timed.
- **Honest abstention**: if the archive does not establish the asked facts, the
  response explains the gap instead of filling it.
- **Streaming**: `POST /api/rag/ask/stream` emits SSE `token`, `final`, and
  `done` events.
- **Conversation safety**: persisted conversations allow four questions,
  serialize concurrent requests, and support idempotent retries by `request_id`.

### Arabic web workspace

The UI is a static RTL frontend served by the FastAPI app at `/`. It includes a
theme-aware 3D globe, a chat panel, personalization controls, and eight
workspaces:

| # | Workspace | Purpose |
| --- | --- | --- |
| 1 | الأخبار عالية الأثر | High-impact alerts with impact label, rationale, and source |
| 2 | رادار المشكلات | Service issues ranked by severity, sector, and governorate |
| 3 | متابعة الأحداث | Events and projects by stage, with a timeline view |
| 4 | النشرة والترندات | Daily digest plus trending people, institutions, and projects |
| 5 | القصص المشتركة | Cross-source story clusters |
| 6 | أرشيف كل الأخبار | Searchable archive with category filters and load-more |
| 7 | مركز عمليات يوتيوب | YouTube registry, coverage gaps, and transcript acquisition status |
| 8 | تليجرام | Public Telegram posts and configured channel counts |

The frontend supports light/dark mode with a compact single-button toggle,
keyboard-accessible tabs, reduced-motion mode, and responsive layouts from
desktop down to 320 px.

### Operations and quality

- Optional Airflow DAGs: newspaper collection every 15 minutes, Telegram at
  `:07/:22/:37/:52`, YouTube metadata every 6 hours.
- Idempotent, additive database loading with a transaction-level advisory lock.
- Structured retrieval traces that do not log secrets or transcript bodies.
- Acceptance and audit scripts under `scripts/` for retrieval quality, chatbot
  snapshots, performance, security, and final-state checks.

## Architecture

```mermaid
flowchart LR
    subgraph SRC[Sources]
        NP[5 Egyptian newspapers]
        TG[25 public Telegram channels]
        YT[Public YouTube evidence]
    end

    subgraph ING[Ingestion and analysis]
        SCR[Scrape and normalize]
        GOLD[Qwen Gold analysis]
        TR[Public transcript pipeline]
    end

    subgraph DATA[Storage]
        DB[(PostgreSQL Gold + RAG)]
    end

    subgraph SERVE[Serving]
        API[FastAPI]
        UI[Arabic RTL web UI]
        RAG[Hybrid retrieval and evidence assessment]
        LLM[Local Ollama LLM]
    end

    NP --> SCR --> GOLD --> DB
    TG --> GOLD
    YT --> TR --> DB
    UI --> API --> RAG
    RAG <--> DB
    RAG --> LLM --> API
```

### Request lifecycle

```mermaid
flowchart TD
    Q[Arabic question] --> N[Normalize and route]
    N --> R[Hybrid retrieval]
    R --> A{Evidence sufficient?}
    A -- yes --> G[Grounded generation]
    A -- no --> C{Discovery available and approved?}
    C -- no --> X[Abstain and explain the gap]
    C -- yes --> D[Bounded discovery and transcript acquisition]
    D --> R2[Mandatory second retrieval]
    R2 --> A
    G --> O[Answer with citations, dates, and timestamps]
```

1. **Normalize and route** the question, including Arabic normalization,
   keyboard-layout mistakes, elongated words, and follow-up resolution.
2. **Retrieve** candidates with hybrid semantic/lexical search, Egypt relevance
   guards, deduplication, and optional geographic/temporal filters.
3. **Assess** whether the retrieved evidence can actually support the answer.
4. **Generate** in Arabic, constrained by the usable evidence and the answer
   contract; deterministic contracts override generic generation where they
   apply.
5. **Discover on demand** only when evidence is insufficient and the user
   approves; then index new transcripts and retrieve again before answering.

For the full component map, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). For
the end-to-end data flow, see [docs/DATA_FLOW.md](docs/DATA_FLOW.md).

## Tech stack

| Layer | Technology | Notes |
| --- | --- | --- |
| Language | Python 3.11+ | Standard-library `unittest`; no pytest dependency required |
| API | FastAPI + Uvicorn | JSON API, SSE streaming, static UI serving |
| Storage | PostgreSQL 15+ | Gold/RAG tables; embeddings stored as `float4[]`; full-text GIN indexes |
| Database adapter | `psycopg2` | Explicit connection configuration; additive loader |
| LLM analysis and answers | Ollama-compatible endpoint | Default model `qwen2.5:3b`; configurable via `LLM_BASE_URL` / `LLM_MODEL` |
| Embeddings | Ollama embeddings | Default `paraphrase-multilingual`; configurable via `RAG_EMBED_MODEL` |
| Newspaper ingestion | `urllib`, BeautifulSoup, lxml | RSS/HTML discovery and extraction |
| Telegram | Public web preview; optional Telethon | MTProto disabled unless credentials exist |
| YouTube | YouTube Data API v3, `youtube-transcript-api`, `yt-dlp`, FFmpeg | Metadata is not evidence; transcript text is |
| Optional transcription | Cohere audio transcription | Disabled by default; paid calls require explicit configuration |
| Frontend | Vanilla JavaScript, Three.js, GSAP, Cairo font | RTL, responsive, light/dark themes |
| Orchestration | Airflow (optional), Docker Compose (optional) | Direct Python runners are the supported local path |
| Tests | `unittest`, Node scripts, acceptance scripts | Offline suite plus DB/Ollama integration checks |

## Repository layout

```text
egypt-news-rag/
├── api/                  FastAPI app, conversation persistence, static UI serving
├── config/               Newspaper and public Telegram source registries
├── dags/                 Optional Airflow DAGs for news, Telegram, and YouTube
├── docs/                 Architecture, setup, data flow, database, and policy docs
├── scripts/              Operational, acceptance, audit, and discovery scripts
├── sql/                  Base Gold/YouTube schemas and numbered migrations
├── src/                  Scrapers, analysis, RAG engine, evidence assessment, loaders
├── tests/                Python unittest suites and seven Node frontend suites
├── web/                  Static Arabic RTL dashboard (HTML/CSS/JS)
├── run_scraper.py        Newspaper pipeline entrypoint
├── docker-compose.yaml   Optional PostgreSQL + Airflow + API stack
├── .env.example          Safe environment template
└── requirements.txt      Python dependencies
```

## Quick start

### Prerequisites

- **Python 3.11+**
- **PostgreSQL 15+** with a database you can use for the archive
- **Ollama** (or an Ollama-compatible endpoint) with:
  - `qwen2.5:3b` for analysis and answer generation
  - `paraphrase-multilingual` for embeddings (or your configured embedding model)
- Optional: a YouTube Data API key, Telegram MTProto credentials, Node.js for
  frontend tests, and a Cohere key only if you explicitly enable audio
  transcription.

> The checked-in schema stores embeddings as `float4[]` and performs similarity
> scoring in the application. `pgvector` is not required by the current
> `sql/gold_schema.sql`; install it only if you add vector-index migrations.

### 1. Clone and install

```powershell
git clone https://github.com/maryam-galal/Egypt-News-Intelligent-RAG-System.git
cd Egypt-News-Intelligent-RAG-System

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux, create the venv with `python3 -m venv .venv`, activate it with
`source .venv/bin/activate`, and use `.venv/bin/python` in the commands below.

### 2. Configure the environment

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set at least:

```dotenv
GOLD_DB_HOST=127.0.0.1
GOLD_DB_PORT=5432
GOLD_DB_NAME=egypt_news_gold
GOLD_DB_USER=postgres
GOLD_DB_PASSWORD=your-password

LLM_BASE_URL=http://127.0.0.1:11434/v1/chat/completions
LLM_MODEL=qwen2.5:3b
```

`TELEGRAM_API_ID`/`TELEGRAM_API_HASH`, `YOUTUBE_API_KEY`, and the Cohere
settings are optional. Database, Telegram, YouTube, Cohere, admin-token, and
CORS settings are documented in [`.env.example`](.env.example); the optional
LLM overrides are summarized in the configuration table below.

### 3. Create the database schema

```powershell
psql -U postgres -c "CREATE DATABASE egypt_news_gold;"
psql -U postgres -d egypt_news_gold -f sql/gold_schema.sql
psql -U postgres -d egypt_news_gold -f sql/youtube_auto_schema.sql

Get-ChildItem sql/migrations/*.sql | Sort-Object Name | ForEach-Object {
  psql -U postgres -d egypt_news_gold -v ON_ERROR_STOP=1 -f $_.FullName
}
```

If `psql` is not on `PATH` on Windows, run these commands from your PostgreSQL
`bin` directory or use pgAdmin's query tool.

> **Review migrations before applying them.** They are additive and idempotent
> by design, but you should still target an explicitly selected database. Never
> point setup or integration commands at a shared/production database.

### 4. Start the API and UI

Make sure Ollama is running, then:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

Open:

- **Web UI:** <http://127.0.0.1:8000/>
- **Interactive API schema:** <http://127.0.0.1:8000/docs>
- **Health check:** <http://127.0.0.1:8000/api/health>

### 5. Seed the archive

Newspapers write Gold JSON files under `data/`; they do not write to PostgreSQL
by themselves. A typical first load:

```powershell
# 1) Scrape, analyze, and build clusters/digest/alerts (writes data/gold/*.json)
.\.venv\Scripts\python.exe run_scraper.py --max-articles 30 --analyze --analysis-limit 30 --insights

# 2) Merge Gold JSON into PostgreSQL (prompts for the DB password)
.\.venv\Scripts\python.exe -m src.db_loader `
  --db-host 127.0.0.1 --db-port 5432 --db-name egypt_news_gold --db-user postgres `
  --gold-json data/gold/gold_analyzed_articles.json

# 3) Collect and analyze the newest public Telegram posts (also loads and indexes them)
.\.venv\Scripts\python.exe -m src.telegram_collector

# 4) Build/embed any chunks still pending
.\.venv\Scripts\python.exe -m src.rag_engine
```

The Gold loader is an **additive merge**: `canonical_url` identifies an article,
populated fields update, absent fields preserve stored values, and the loader
never deletes rows. It requires explicit database arguments and is serialized by
a PostgreSQL advisory lock. See [docs/DATABASE.md](docs/DATABASE.md) and
[docs/manual_workflow.md](docs/manual_workflow.md).

### Optional: Docker Compose

```powershell
docker compose up -d
```

The Compose stack starts PostgreSQL for Airflow metadata, the Airflow
webserver/scheduler, and the API on port `8000`. It expects the **Gold** database
and Ollama to be reachable from the containers (the defaults use
`host.docker.internal`); it does not create or seed `egypt_news_gold` for you.
Container definitions were not exercised in the reference environment — review
volumes, credentials, and database targets before deployment.

## API reference

The full OpenAPI schema is available at `/docs` while the server is running.

| Area | Method and path | Purpose |
| --- | --- | --- |
| Health | `GET /api/health` | Liveness check |
| Overview | `GET /api/overview` | Counts, categories, sources, latest digest |
| News | `GET /api/high-impact` | High-impact alerts (`limit`, `label`, `only_new_logic`) |
| News | `GET /api/issues` | Service issues (`severity`, `sector`, `limit`) |
| News | `GET /api/events` | Events by stage (`status`, `limit`) |
| News | `GET /api/events/{event_id}` | Event details and story timeline |
| News | `GET /api/clusters` | Multi-source story clusters |
| News | `GET /api/articles` | Searchable archive (`q`, `category`, `source`, paging) |
| Geography | `GET /api/governorates` | All 27 governorates with live counts |
| Geography | `GET /api/governorates/{name}` | Articles, events, and issues for one governorate |
| Personalization | `GET /api/personalized-feed` | Feed by governorate/category/days; preferences stay in the browser |
| Entities | `GET /api/entities/top` | Trending entities (`entity_type`, `limit`) |
| Entities | `GET /api/entities/{name}/articles` | Articles mentioning an entity |
| Telegram | `GET /api/telegram` | Newest public Telegram posts (`q`, paging) |
| Telegram | `GET /api/telegram/sources` | Configured channels and ingested counts |
| Telegram | `POST /api/admin/ingest-telegram` | One bounded collection pass (admin token if configured) |
| RAG | `POST /api/rag/conversations` | Create a four-question conversation |
| RAG | `POST /api/rag/ask` | Answer a question and return sources |
| RAG | `POST /api/rag/ask/stream` | Stream tokens and the final response via SSE |
| RAG | `GET /api/rag/conversations/{id}` | Conversation state and remaining questions |
| Discovery | `POST /api/rag/discovery/approve` | Approve a pending, bounded discovery request |
| Discovery | `POST /api/rag/discovery/decline` | Decline a pending discovery request |
| Discovery | `GET /api/rag/discovery/status` | Discovery approval/job status |
| YouTube | `GET /api/youtube/metadata-search` | Search cached metadata only, never transcripts |
| YouTube | `GET /api/youtube/registry` | Channel registry, ranking, and coverage gaps |
| YouTube | `GET /api/youtube/acquisition` | Acquisition state and summaries |
| YouTube | `POST /api/youtube/acquisition/{video_id}/acquire` | Run the public transcript priority chain |
| YouTube | `GET /api/youtube/acquisition/{video_id}/transcript` | Inspect a stored transcript |
| Admin | `POST /api/rag/sync` | Rebuild pending chunks/embeddings (admin token if configured) |

### Example: ask a question

```bash
CONVERSATION_ID=$(curl -s -X POST http://127.0.0.1:8000/api/rag/conversations \
  | python -c "import json,sys; print(json.load(sys.stdin)['conversation_id'])")

curl -s http://127.0.0.1:8000/api/rag/ask \
  -H "Content-Type: application/json" \
  -d "{\"question\":\"ما آخر أخبار الصحة في مصر؟\",\"conversation_id\":\"$CONVERSATION_ID\"}"
```

The response includes the Arabic answer and the cited `sources`. Add
`governorate`, `category`, `days`, `date_preset`, `date_from`/`date_to`,
`top_k`, or `source_types` to narrow retrieval. A single conversation accepts
four questions; start a new conversation after that.

> **Admin authentication:** when `EGYPT_NEWS_ADMIN_TOKEN` is set, admin and
> acquisition POST endpoints require the `X-Admin-Token` header. Set it for any
> shared environment; CORS defaults to localhost origins only.

## Testing

The standard offline suite uses the standard library and does not need a
database or external service:

```powershell
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Reference result: **697 tests passed, 16 skipped** (`OK (skipped=16)`). Four
modules (`test_db_queries`, `test_question_bank_routing`, `test_rag_benchmark`,
`test_router_eval`) are standalone diagnostic scripts and report `NO TESTS RAN`
when discovered — that is expected.

Focused suites:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_telegram_collector -v
.\.venv\Scripts\python.exe -m unittest tests.test_youtube_on_demand_discovery_unit -v
.\.venv\Scripts\python.exe -m unittest tests.test_retrieval_quality_gaps -v
.\.venv\Scripts\python.exe -m unittest tests.test_rag_evidence_assessment_unit -v
.\.venv\Scripts\python.exe -m unittest tests.test_youtube_timestamp_alignment_unit -v
```

Frontend checks (Node.js):

```powershell
Get-ChildItem tests -Filter '*_frontend.js' | ForEach-Object {
  node $_.FullName
}
```

Database- and Ollama-backed integration tests are not part of the offline
suite. Use a disposable database (for example `egypt_news_rag_public_test`) and
a local model endpoint, and never point them at a shared archive. The acceptance
replay lives in `scripts/retrieval_quality_acceptance.py`.

## Configuration reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOLD_DB_HOST` | `127.0.0.1` (non-Docker) | PostgreSQL host |
| `GOLD_DB_PORT` | `5432` | PostgreSQL port |
| `GOLD_DB_NAME` | `egypt_news_gold` | Archive database name |
| `GOLD_DB_USER` / `GOLD_DB_PASSWORD` | `postgres` / empty | Database credentials |
| `LLM_BASE_URL` | local Ollama chat endpoint | OpenAI-compatible chat endpoint |
| `LLM_MODEL` | `qwen2.5:3b` | Analysis and answer model |
| `LLM_API_KEY` | `ollama` | API key for the configured endpoint |
| `RAG_EMBED_MODEL` | `paraphrase-multilingual` | Embedding model |
| `EGYPT_NEWS_ADMIN_TOKEN` | empty | Protects admin/acquisition POST endpoints when set |
| `CORS_ALLOWED_ORIGINS` | localhost origins | Comma-separated browser origins; never use `*` |
| `TELEGRAM_API_ID` / `TELEGRAM_API_HASH` | empty | Optional Telethon MTProto modes |
| `YOUTUBE_API_KEY` | empty | YouTube Data API metadata/discovery |
| `YOUTUBE_ON_DEMAND_ENABLED` | `false` | Enable consent-gated on-demand discovery |
| `COHERE_API_KEY` | empty | Optional paid audio transcription |
| `COHERE_TRANSCRIPTION_ENABLED` | `false` | Explicitly enable Cohere calls |
| `YOUTUBE_DISCOVERY_ALLOW_COHERE` | `false` | Allow Cohere in on-demand acquisition |

The full set of discovery bounds and cooldowns is in
[`.env.example`](.env.example) and [docs/YOUTUBE_ON_DEMAND.md](docs/YOUTUBE_ON_DEMAND.md).

## Scheduled jobs (optional)

Airflow is optional; the direct runners above are the supported local workflow.

| DAG | Schedule | Work |
| --- | --- | --- |
| `egypt_news_scraping_dag` | `*/15 * * * *` | Newspaper scrape, analysis, and insights |
| `telegram_news_dag` | `7,22,37,52 * * * *` | Bounded public Telegram collection |
| `egypt_news_youtube_dag` | `0 */6 * * *` (override with `YOUTUBE_AUTO_SCHEDULE`) | Keyword-driven YouTube metadata collection |

The Compose file exposes Airflow on port `8085`. See
[docs/manual_workflow.md](docs/manual_workflow.md) for the non-Airflow path.

## Security and data policy

- **Never commit credentials.** `.env` and `.env.*` are ignored; only
  `.env.example` is tracked. Telegram session files are ignored too.
- **Use an admin token** for shared deployments. Without
  `EGYPT_NEWS_ADMIN_TOKEN`, admin POST endpoints rely on network isolation.
- **CORS is restricted** to localhost by default; set explicit origins if the UI
  is hosted elsewhere. Never use `*`.
- **Only public content is collected.** The transcript pipeline does not bypass
  logins, DRM, CAPTCHAs, or private content. Publisher permission rules still
  apply.
- **Paid transcription is opt-in.** Cohere calls require a real key plus
  `COHERE_TRANSCRIPTION_ENABLED=true` (and
  `YOUTUBE_DISCOVERY_ALLOW_COHERE=true` for on-demand discovery). Whisper is not
  used.
- **API responses redact local paths** and do not echo secrets or full
  transcript bodies in diagnostics.
- **The database loader is additive.** It never runs `DELETE`, `TRUNCATE`, or
  `DROP`; the separate, bounded `scripts/clean_stale_alerts.py` utility is the
  documented maintenance delete.

## Known limitations

- **Archive-dependent answers.** Freshness and coverage are limited by what has
  been ingested. The system abstains when evidence is insufficient; it is not a
  live news wire.
- **Local reference environment.** Live Cohere transcription, production-scale
  Airflow, and Docker deployments were not exercised in the reference
  environment. Validate them before relying on them.
- **YouTube requires public access and quota.** Live discovery needs a valid
  `YOUTUBE_API_KEY`; transcript acquisition depends on public captions or
  permitted publisher sources.
- **Fuel-price questions** are answered only when verified pump prices for both
  fuel types exist in the archive; otherwise the system correctly abstains.
- **Historical documents may be snapshots.** Some reports under `docs/` and the
  repository root describe earlier verification runs; prefer this README and
  the dated docs for current behavior.

See [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) for environment-specific
notes.

## Documentation

| Document | What it covers |
| --- | --- |
| [docs/SETUP.md](docs/SETUP.md) | Full local setup and run commands |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, principles, and request flow |
| [docs/DATA_FLOW.md](docs/DATA_FLOW.md) | End-to-end ingestion, retrieval, and discovery flow |
| [docs/DATABASE.md](docs/DATABASE.md) | Tables, migrations, loader rules, and disposable DBs |
| [docs/TECHNOLOGIES.md](docs/TECHNOLOGIES.md) | Runtime stack, models, and external services |
| [docs/PROJECT_EXPLANATION.md](docs/PROJECT_EXPLANATION.md) | Purpose, Egypt relevance rules, and answer contract |
| [docs/TELEGRAM.md](docs/TELEGRAM.md) | Public Telegram collection, optional MTProto, API, schema |
| [docs/YOUTUBE_ON_DEMAND.md](docs/YOUTUBE_ON_DEMAND.md) | Consent-gated discovery, bounds, and transcript priority |
| [docs/YOUTUBE_TRANSCRIPT_PHASE1.md](docs/YOUTUBE_TRANSCRIPT_PHASE1.md) | Transcript acquisition design and verification |
| [docs/authorized_transcript_workflow.md](docs/authorized_transcript_workflow.md) | Permission-backed transcript workflow |
| [docs/youtube_channel_registry.md](docs/youtube_channel_registry.md) | Channel registry and verification rules |
| [docs/unified_document_architecture.md](docs/unified_document_architecture.md) | Shared document/provenance model |
| [PROJECT_TECHNICAL_DOCUMENTATION.md](PROJECT_TECHNICAL_DOCUMENTATION.md) | Dated technical inspection snapshot |
| [RAG_PROJECT_EXPLANATION.md](RAG_PROJECT_EXPLANATION.md) | Long-form project and RAG explanation |

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) first.

- Keep code consistent with the existing `src/`, `api/`, `tests/`, `scripts/`,
  and `docs/` structure.
- Add or update standard-library `unittest` coverage for behavior changes.
- Never commit secrets, session files, database backups, or paid-service keys.
- Preserve the answer contract: evidence-grounded Arabic, supporting citations,
  source dates, YouTube timestamps, and explicit uncertainty.
- Do not run paid API calls or destructive database operations without explicit
  approval.

## Project status

Phase 1 is a working local reference implementation: multi-source ingestion,
Gold analysis, hybrid RAG with evidence assessment, deterministic contracts,
consent-gated YouTube discovery, an Arabic RTL dashboard, and a documented API
are in place. The next step is production hardening — deployment, observability,
live-service validation, and operational runbooks — not a rewrite.
