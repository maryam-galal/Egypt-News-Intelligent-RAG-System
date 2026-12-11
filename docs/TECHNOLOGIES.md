# Technologies

This document lists the technologies and libraries used by the project.

## Runtime and data storage

- **Python 3.11+** with standard-library modules (json, re, datetime,
  zoneinfo, unittest for offline tests).
- **PostgreSQL** with the **pgvector** extension for vector similarity.
  The active database is `egypt_news_gold` (connection settings come from
  `.env` / the explicit loader arguments).
- **psycopg2** (psycopg2-binary) for the Python↔PostgreSQL adapter.

## Local model services (for analysis and answer generation)

- **Ollama** endpoint (default `http://127.0.0.1:11434/v1/chat/completions`),
  configurable through `LLM_BASE_URL`.
- Installed local models observed in this environment:
  - `qwen2.5:3b` (question answering / summarization)
  - `paraphrase-multilingual` (paraphrase/embedding-style models)
  - `bge-m3` (embedding model)

Retrieval uses hybrid scoring: vector similarity (embeddings) plus lexical
(scoring) with configurable weights. Embeddings are stored in PostgreSQL
(`article_chunks.embedding` float4[] and `rag_documents.embedding`).
The exact retrieval implementation lives in `src/rag_engine.py`.

## YouTube integration

- **YouTube Data API v3** (via `YOUTUBE_API_KEY`) for metadata search,
  channel registry, and bounded on-demand discovery.
- **yt-dlp** for downloading public YouTube audio.
- **imageio-ffmpeg** (bundled FFmpeg binary) for audio chunk splitting.
  The Python module `imageio_ffmpeg.get_ffmpeg_exe()` locates the binary.
- **youtube-transcript-api** for caption/transcript retrieval.
- Public caption/transcript routes are also supported without yt-dlp
  (caption tracks from the watch page).

## Transcription (optional audio path)

- **Cohere** transcription API (`cohere-transcribe-arabic-07-2026`) via the
  official `cohere` Python client. The endpoint is configurable via
  `COHERE_TRANSCRIPTION_ENDPOINT`; the official
  `https://api.cohere.com/v2/audio/transcriptions` is the default.
- The audio path requires **all** of: a real `COHERE_API_KEY`,
  `COHERE_TRANSCRIPTION_ENABLED=true`, and
  `YOUTUBE_DISCOVERY_ALLOW_COHERE=true` (for on-demand discovery).
- Without those settings the pipeline records
  `cohere_transcription_disabled` / `cohere_api_key_missing` and never
  reports a fake success. Live Cohere calls were not approved in this
  environment.

**Whisper is not used** for this project.

## Web and API

- **FastAPI** + **uvicorn** for the API (`api/app.py`), served at
  `http://127.0.0.1:8000` by default.
- Static frontend under `web/` (RTL layout, Three.js + GSAP based).

## Airflow (optional, not required)

Airflow is optional. Native DAG loading was not available in the
development environment; the manual workflow (`run_scraper.py`,
`src/db_loader.py`, direct Python stages) is the supported path. Docker
files (`docker-compose.yaml`, `Dockerfile.airflow`) are provided for
container-based deployment but were not exercised in this environment.

## Other

- **requests**-style HTTP via the standard library where used; the code
  prefers the official clients listed above.
- Tests use `unittest` (standard library); `pytest` is not required.
