# Egypt news RAG (phase 1)

An Egypt-focused news retrieval-augmented (RAG) system over a PostgreSQL
"Gold" archive of Egyptian newspaper articles, public Telegram channel posts,
and YouTube evidence (public captions, transcripts, or audio-derived
transcripts). The chatbot answers questions in Arabic, cites only supporting
evidence, and discloses uncertainty, disagreement, and missing coverage.

This repository is the phase 1 codebase. It is not a hosted service; it runs
locally against a PostgreSQL database (`egypt_news_gold`) and, for local
answer generation, an Ollama-compatible endpoint.

## What the system does

- Ingests Egyptian newspaper articles (scrape → transform → analyze →
  Gold/PostgreSQL), public Telegram channel posts (`t.me/s/<handle>`, optional
  Telethon MTProto backfill/streaming), and YouTube evidence (metadata, public
  captions, permission-free transcripts, or audio + transcription).
- Retrieves evidence with a hybrid semantic/lexical search over the archive,
  with geographic and temporal filtering and evidence-sufficiency
  assessment.
- Answers questions in Arabic. Answers are evidence-grounded: they cite only
  sources that support the cited claims, include source dates, and include
  YouTube timestamps where the evidence is timed transcript audio.
- Supports on-demand YouTube discovery: retrieve → assess → search →
  rank/filter → acquire/index transcript → mandatory second retrieval →
  reassess → answer.
- Deterministic contracts for recurring question shapes (identities,
  weather forecasts, fuel prices, gold prices) so the answer never invents
  numbers, persons, or "today" facts that the archive does not establish.

## Egypt relevance rules

Egypt is the collection scope. Evidence is Egypt-relevant only when it ties
to Egypt as a location, an Egyptian entity/institution, or an
internationally significant impact of Egypt. Incidental Cairo mentions,
Egyptian publisher names, an Egyptian person mentioned in passing, a news
category, or the word "Egypt" alone are not sufficient. See
`docs/PROJECT_EXPLANATION.md` for the full rules.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Component map, request flow, and pipeline stages |
| [docs/TECHNOLOGIES.md](docs/TECHNOLOGIES.md) | PostgreSQL/pgvector, Ollama models, YouTube APIs, yt-dlp/FFmpeg, Cohere, FastAPI |
| [docs/DATA_FLOW.md](docs/DATA_FLOW.md) | End-to-end data flow from scraping to answers |
| [docs/YOUTUBE_ON_DEMAND.md](docs/YOUTUBE_ON_DEMAND.md) | On-demand YouTube discovery, query plans, limits, transcript priority |
| [docs/TELEGRAM.md](docs/TELEGRAM.md) | Public Telegram collection, optional MTProto, API, schema, tests |
| [docs/DATABASE.md](docs/DATABASE.md) | Schema tables, migrations, connection configuration, loader rules |
| [docs/SETUP.md](docs/SETUP.md) | Prerequisites, environment setup, and run commands |
| [docs/PROJECT_EXPLANATION.md](docs/PROJECT_EXPLANATION.md) | Purpose, relevance rules, and answer contract |
| [docs/KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | Known limitations and what was not verified live |

Additional in-repo reports (historical snapshots) include the acceptance
reports at the repository root, for example
`RETRIEVAL_QUALITY_ACCEPTANCE_20261211.md` (current acceptance replay) and
`FINAL_REPORT.md`.

## Setup (summary)

Prerequisites: Python 3.11+, PostgreSQL with pgvector, and (for local
answer generation) an Ollama-compatible endpoint. Configuration is read
from `.env` (see `.env.example`). The full steps are in
[docs/SETUP.md](docs/SETUP.md).

Typical local commands (adjust paths for your environment):

```powershell
# Windows, project venv
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Tests

The standard test command (Windows, project venv):

```powershell
$env:PYTHONIOENCODING='utf-8'; .\.venv\Scripts\python.exe -m unittest discover -s tests
```

Focused suites (deterministic, offline) include:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_youtube_on_demand_discovery_unit -v
.\.venv\Scripts\python.exe -m unittest tests.test_retrieval_quality_gaps -v
.\.venv\Scripts\python.exe -m unittest tests.test_rag_evidence_assessment_unit -v
```

Live/local integration tests need the configured PostgreSQL database and
local Ollama; they are not run by default. See
[docs/SETUP.md](docs/SETUP.md) for details.

## Security notes

- `.env` and Telegram MTProto session files are git-ignored; never commit
  credentials or `data/telegram_news_session*`.
- Live paid calls (Cohere transcription) were not enabled; Cohere audio
  transcription stays disabled unless explicitly enabled with a real key and
  approval.
- Whisper is not used for this project.
