# Manual project workflow

Airflow is intentionally not required for the current development workflow. The
commands below use the existing Python pipeline directly.

## Scrape and prepare newspaper data

```powershell
py run_scraper.py --max-articles 30
```

This discovers configured newspaper sources, extracts article pages, and writes
the Bronze/Silver and model-input files under `data/`.

## Scrape, analyze, and generate Gold insights

```powershell
py run_scraper.py --max-articles 30 --analyze --analysis-limit 30 --insights
```

`--analyze` uses the configured Qwen/Ollama endpoint. `--insights` builds story
clusters, a daily digest, and alerts from the Gold JSON. Both stages are optional
so scraping can be used without starting a model service.

## Resume from existing local files

```powershell
py run_scraper.py --skip-scrape --analyze --analysis-limit 30 --insights
```

This skips newspaper network requests and uses the existing LLM input and Gold
files. The supplied `gold_analyzed_articles (1).json` is accepted as a read
fallback when the canonical `gold_analyzed_articles.json` does not exist. The
analysis pipeline writes its continuing output to the canonical filename and
does not rename or overwrite the supplied copy.

## Serve the web app

```powershell
py -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

The API reads PostgreSQL through the existing connection configuration. Start
it only when that database is available. The manual scraper does not restore a
backup or write to PostgreSQL. Database loading and migration execution remain
separate steps so development runs cannot silently target the configured DB.

## Safe Gold database loading

`src/db_loader.py` is an additive merge. It requires an explicit database host,
port, name, and user; it does not select the database from `.env`. The password
is requested interactively and is not echoed or placed in the command line.
Always rehearse a load on a disposable database before selecting a shared
development database.

Merge rules:

- `canonical_url` identifies an article. Populated incoming article fields may
  update it; absent, `NULL`, or blank fields preserve stored values. In
  particular, a blank/missing `summary_generated` never clears the approved
  summary.
- Entities, impacts, events, locations, and issues merge by their existing key
  or natural identity. Missing child rows are retained. A present event updates
  populated event fields and adds locations; absent event/issue/entity input
  does not delete old facts.
- Alerts merge by canonical URL. Clusters merge by `cluster_id`, and their
  memberships by `(cluster_id, canonical_url)`. An input run never removes
  clusters or memberships omitted from that run.
- A digest is identified by `generated_at_cairo`; a non-empty payload for that
  same timestamp updates that digest snapshot. Other digest timestamps remain.
- LLM failures append idempotently. Migration
  `002_llm_failure_identity.sql` adds a nullable identity and partial unique
  index for new imports. Existing failure rows are not rewritten. Without that
  migration, the loader uses a transaction-local natural-key check.
- Gold rows commit in one transaction. RAG chunk/embedding sync runs afterward
  against the same explicit database config. Existing chunk identities are
  `(article_id, chunk_index)`; unchanged chunk text keeps its embedding, while
  changed text invalidates and recomputes that embedding. A RAG error is
  reported separately and does not roll back the already committed Gold rows.
- A PostgreSQL transaction-level advisory lock serializes concurrent Gold
  loader runs so child-row `NOT EXISTS` checks cannot race with another run of
  this loader. Existing database uniqueness still protects article, entity,
  impact, event, cluster, digest, failure-key, and RAG chunk identities. Issues
  and event locations have no natural-key unique constraints in the approved
  schema; the loader lock protects its own writes, but external writers can
  bypass it. Do not add a unique index until the existing data is audited for
  duplicates on a disposable restore.

The loader and RAG sync do not run `DELETE`, `TRUNCATE`, or `DROP`. The separate
`scripts/clean_stale_alerts.py` maintenance utility issues a bounded `DELETE`
against stale alert rows; it is not invoked by the loader workflow.

### Create the named disposable test database

The integration test refuses to run unless `current_database()` is exactly
`egypt_news_gold_loader_test`. Use a fresh UTF-8 PostgreSQL cluster on port
55440; do not point that port at a shared server. On Windows with PostgreSQL
installed in the standard location:

```powershell
$testPgDir = Join-Path $env:TEMP "egypt_news_gold_loader_test_pg"
& "C:\Program Files\PostgreSQL\18\bin\initdb.exe" -D $testPgDir -U postgres -A trust -E UTF8
& "C:\Program Files\PostgreSQL\18\bin\pg_ctl.exe" -D $testPgDir -o "-p 55440 -h 127.0.0.1" -l (Join-Path $testPgDir "server.log") start
& "C:\Program Files\PostgreSQL\18\bin\createdb.exe" -h 127.0.0.1 -p 55440 -U postgres egypt_news_gold_loader_test
```

Run the standard-library integration tests with the project interpreter (no
pytest dependency is required):

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_db_loader_safe -v
```

Stop and remove only this disposable cluster after testing. Never change the
test file’s fixed host, port, or database name to target another database.

### Run a reviewed load and continue the manual workflow

After the disposable rehearsal succeeds, explicitly select the intended
database. This command prompts for the database password:

```powershell
py src/db_loader.py --db-host 127.0.0.1 --db-port 55440 --db-name egypt_news_gold_loader_test --db-user postgres --gold-json data/gold/gold_analyzed_articles.json
```

Then continue with the direct runner for newspaper collection, analysis, and
Gold insights:

```powershell
py run_scraper.py --max-articles 30 --analyze --analysis-limit 30 --insights
```

The runner does not load the database. Run the explicit loader command again
when a reviewed Gold JSON update should be merged. To serve the frontend and
RAG API, configure its runtime connection for the database you intend to use,
then run the `uvicorn` command above. Do not use a production/shared database
for these integration tests.

## YouTube research and unified document preparation

The YouTube channel research registry schema and verification rules are in
[`docs/youtube_channel_registry.md`](youtube_channel_registry.md). The shared
document contracts and current/future source boundaries are in
[`docs/unified_document_architecture.md`](unified_document_architecture.md).
Registry entries default to unverified with ingestion disabled. These files do
not enable API requests or text processing.

## Metadata-only YouTube collection

The manual collector uses only the `YOUTUBE_API_KEY` entry from the local
`.env` file as a fallback when that process environment variable is unset. It
never prints the key. The project root `.env.example` is not a place for real
credentials. Requests are restricted to one channel ID per command. This flow
collects only API metadata; it does not fetch captions, media, transcripts, or
run analysis. Metadata is stored in a separate per-channel JSON file under
`data/youtube_api_metadata/`, never in transcript tables or Gold/RAG records.
Expired API metadata is removed after 30 days. Refresh known metadata at least
within that period. Do not use these files for cross-channel API metrics.

Small one-channel probe (limit to a few records):

```powershell
.\.venv\Scripts\python.exe scripts\collect_youtube_metadata.py --channel-id UCelk6aHijZq-GJBBB9YpReA --days 10 --max-videos 5
```

Collect the 10-day window after the small probe succeeds:

```powershell
.\.venv\Scripts\python.exe scripts\collect_youtube_metadata.py --channel-id UCelk6aHijZq-GJBBB9YpReA --days 10
```

Refresh cached video metadata without collecting additional uploads:

```powershell
.\.venv\Scripts\python.exe scripts\collect_youtube_metadata.py --channel-id UCelk6aHijZq-GJBBB9YpReA --days 1 --max-videos 1 --refresh-known
```

The refresh command also checks the newest playlist item; it may add that item
if it is new. Each run reports API request count/quota estimate, unique videos,
duplicates, already-known items, unavailable/private items, expired metadata
removed, and failures. `channels.list`, `playlistItems.list`, and `videos.list`
are used; `search.list` is not used. The cache is keyed per channel and the
collector does not aggregate owners. Registry identity verification, API policy
compliance, and transcript licensing remain separate gates. A video appearing
in this metadata cache does not authorize transcript acquisition or chatbot
processing.

## Batch YouTube source discovery (Phase 1)

Build a normalized research inventory from the existing publisher-first seed list
without making network requests:

```powershell
py scripts\discover_youtube_sources.py
```

This writes `research/youtube_channel_scope/generated_candidate_inventory.csv`.
All rows remain candidates; the command does not verify ownership, assess reliability,
approve channels, enable ingestion, or write to PostgreSQL.

Run an explicit video-first discovery query only when needed:

```powershell
py scripts\discover_youtube_sources.py --video-query "أخبار مصر" --max-results 50
```

Each `--video-query` uses one `search.list` request (each additional page would be
another request). Search results are saved separately under the ignored
`data/youtube_api_discovery/` cache with a 30-day expiry. They are discovery leads
only and are not merged into the research inventory or used for ranking. The
command never fetches transcripts, captions, audio, or video.
