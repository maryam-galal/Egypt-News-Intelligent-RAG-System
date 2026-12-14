# Telegram ingestion

Telegram channel posts are ordinary public news documents in this system.
Every ingested post has:

- one `analyzed_articles` row (the Gold analysis),
- one `source_documents` row with `source_type = 'telegram'`,
- one `content_sources` row per channel,
- semantic chunks and embeddings built by the standard RAG sync.

No permission grant is required, because a channel post is published by the
channel itself. This mirrors the newspaper rule, not the YouTube rule.

## Collection modes

### 1. Public web preview (default, no credentials)

`src/telegram_collector.py` reads `https://t.me/s/<handle>` and parses the
public message blocks. It is bounded, retry-safe, and skips posts that are
already present by `canonical_url`.

```powershell
.\.venv\Scripts\python.exe -m src.telegram_collector
```

Or from Python:

```python
from src.telegram_collector import run_telegram_news_pipeline

stats = run_telegram_news_pipeline(limit_per_source=3, use_llm_analysis=True)
```

### 2. Airflow schedule

`dags/telegram_news_dag.py` runs at `:07, :22, :37, :52` every hour, staggered
from the newspaper scraper. Parameters:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `limit_per_source` | 5 | Newest posts fetched from each channel |
| `use_llm_analysis` | true | Run the Qwen Gold analysis; otherwise use fast heuristics |

### 3. Optional MTProto (Telethon)

`src/telegram_mtproto.py` can discover channels, backfill history, or stream
new posts in real time. It requires:

```dotenv
TELEGRAM_API_ID=12345678
TELEGRAM_API_HASH=your_api_hash
```

Then:

```powershell
.\.venv\Scripts\python.exe -m src.telegram_mtproto --discover
.\.venv\Scripts\python.exe -m src.telegram_mtproto --backfill --limit 10
.\.venv\Scripts\python.exe -m src.telegram_mtproto --stream
```

MTProto is not required for normal operation and is disabled unless
credentials exist. The session file is stored under `data/telegram_news_session`.

## Configuration

`config/telegram_sources.json`:

```json
{
  "telegram_channels": [
    { "source_name": "اليوم السابع (تليجرام)", "handle": "youm7official", "egypt_focus": true }
  ]
}
```

`egypt_focus` is documentation/metadata for operators. It does not currently
filter ingestion; the RAG layer's Egypt-relevance rules decide what evidence
answers a query.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/telegram` | Newest Telegram posts (`limit`, `offset`, `q`) |
| GET | `/api/telegram/sources` | Configured channels with ingested counts |
| POST | `/api/admin/ingest-telegram` | One bounded collection pass (admin token if configured) |

The UI exposes the same data in **tab 8: تليجرام**.

## Schema

Migration `sql/migrations/011_telegram_sources.sql`:

- adds `telegram` to the `content_sources` and `source_documents` source-type
  checks,
- recreates `eligible_gold_articles` and `eligible_rag_articles` so Telegram
  documents are public evidence,
- keeps YouTube permission rules unchanged,
- records `011_telegram_sources` in the `schema_migrations` ledger.

Telegram documents are stored with `source_type = 'telegram'`. Retrieval runs
the public-text family for `source_types=("newspaper",)`, and that family
includes Telegram, so a normal question (`source_types=None`) searches
newspaper + Telegram in one pass and YouTube transcripts in the other.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_telegram_collector -v
```
