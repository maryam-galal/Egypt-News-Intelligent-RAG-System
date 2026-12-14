# Setup

This document describes how to set up the project locally and run it.

## Prerequisites

- Python 3.11+ (project venv: `.\.venv\Scripts\python.exe` on Windows).
- PostgreSQL with the pgvector extension installed.
- Ollama running locally with the models listed in
  [docs/TECHNOLOGIES.md](TECHNOLOGIES.md) (`qwen2.5:3b`,
  `paraphrase-multilingual`, `bge-m3`), or an Ollama-compatible endpoint
  reachable via `LLM_BASE_URL`.
- Optional: `yt-dlp`, `imageio-ffmpeg` (for the audio transcript path),
  Node.js (for frontend tests).

## Environment

Copy `.env.example` to `.env` and fill in the database connection values.
`.env` is git-ignored; never commit credentials. The key variables are:

```text
GOLD_DB_HOST=...
GOLD_DB_PORT=5432
GOLD_DB_NAME=egypt_news_gold
GOLD_DB_USER=...
GOLD_DB_PASSWORD=...

# Optional: enable on-demand YouTube discovery
YOUTUBE_API_KEY=
YOUTUBE_ON_DEMAND_ENABLED=false

# Optional: Telegram MTProto (public t.me/s collection needs no credentials)
TELEGRAM_API_ID=
TELEGRAM_API_HASH=

# Optional: require X-Admin-Token on admin POST endpoints
EGYPT_NEWS_ADMIN_TOKEN=

# Optional: Cohere audio transcription (disabled unless explicitly enabled)
COHERE_API_KEY=
COHERE_TRANSCRIPTION_ENABLED=false
```

Live Cohere transcription requires a real key and explicit approval; it is
not enabled by default. Whisper is not used.

## Database

Apply the schema and migrations:

```powershell
psql -h localhost -p 5432 -U postgres -d egypt_news_gold -f sql/gold_schema.sql
psql -h localhost -p 5432 -U postgres -d egypt_news_gold -f sql/youtube_auto_schema.sql
```

Then apply the numbered files in `sql/migrations/` in order. For a
disposable test database, create a cluster on a separate port (the
integration tests expect a database named
`egypt_news_rag_public_test`).

See [docs/DATABASE.md](DATABASE.md) for the table list and loader rules.

## Local newspaper workflow (Airflow is optional)

Airflow is not required. Use the direct runner:

```powershell
py run_scraper.py --max-articles 30
py run_scraper.py --max-articles 30 --analyze --analysis-limit 30 --insights
```

Analysis uses the configured Ollama endpoint. To load Gold JSON into the
database, rehearse on a disposable database with
`py src/db_loader.py --db-host ... --db-port ... --db-name ... --db-user ... --gold-json ...`
(the password is prompted interactively).

## API

Start the API with uvicorn:

```powershell
py -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

The API serves the RAG chat endpoints, overview endpoints, and the
YouTube registry/acquisition endpoints. The static frontend is served
from the same host.

## Tests

Offline/deterministic tests (no database or external service):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Focused offline suites:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_youtube_on_demand_discovery_unit -v
.\.venv\Scripts\python.exe -m unittest tests.test_retrieval_quality_gaps -v
.\.venv\Scripts\python.exe -m unittest tests.test_rag_evidence_assessment_unit -v
.\.venv\Scripts\python.exe -m unittest tests.test_youtube_timestamp_alignment_unit -v
```

Database integration tests need the disposable test database described in
[docs/DATABASE.md](DATABASE.md). Live Ollama-backed answer tests need a
local Ollama endpoint.

Frontend/node tests (if Node is available):

```powershell
node tests/test_youtube_acquisition_frontend.js
```

## Known environment limits

- Airflow native DAG loading requires Airflow to be installed (not in
  this environment).
- The Docker engine is not available in this environment.
- Live Cohere transcription requires explicit approval and a real key.
