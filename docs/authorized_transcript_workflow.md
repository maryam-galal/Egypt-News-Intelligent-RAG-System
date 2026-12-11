# Authorized transcript workflow

This workflow accepts transcript text supplied as a local JSON record. It makes no network requests to YouTube and does not fetch, scrape, or download captions, audio, or video. Use invented text for tests or a transcript for which the content owner/provider has documented the specific permissions being exercised.

## Required record

```json
{
  "source": {
    "video_id": "synthetic-video-001",
    "original_url": "https://www.youtube.com/watch?v=synthetic-video-001",
    "title": "عنوان اختباري اصطناعي",
    "channel_name": "Synthetic Publisher",
    "channel_id": "synthetic-channel-001",
    "published_at": "2025-12-30T10:00:00+00:00"
  },
  "transcript": {
    "language": "ar",
    "provenance": "creator_provided_caption",
    "segments": [
      {"sequence": 0, "start_ms": 1200, "end_ms": 2200, "text": "نص عربي اصطناعي", "speaker_label": "مذيع", "discourse_role": "reporting"}
    ]
  },
  "authorization": {
    "status": "authorized",
    "basis": "creator_supplied",
    "grant_reference": "synthetic-grant-1",
    "granted_by": "Synthetic rights holder",
    "license_reference": "synthetic-license-1",
    "evidence_url": "https://example.invalid/authorization/synthetic-1",
    "retention_policy": "indefinite",
    "allowed_operations": ["retain", "analyze", "embed", "retrieve", "display", "aggregate"]
  }
}
```

The adapter accepts provenance values `creator_provided_caption`, `licensed_provider_transcript`, `asr_from_authorized_audio`, and `public_youtube_transcript_ui`. The latter records only that the text was copied from the public YouTube transcript interface; visibility does not grant reuse rights. It still requires a matching, active, reviewed grant with `other_documented` basis and all operation scopes. Arabic language tags, a matching video ID/URL, ordered timestamp segments, an explicit retention rule, license/grant reference, HTTPS evidence URL, and scope including `retain` are required. Migration 006 adds the provenance value and nullable end offset; it must be reviewed and applied to the intended database before that format is ingested. Analysis persistence additionally requires `analyze` and `aggregate`; RAG indexing requires `embed` and `retrieve`, and retrieval/display requires `retrieve`, `display`, and `aggregate`.

## Database configuration and loading

1. Create a disposable PostgreSQL database with UTF-8 encoding and a conspicuous name, such as `egypt_transcript_pipeline_test`. Use a local loopback host and a test-only role. Never supply the application database configuration.
2. Apply `sql/gold_schema.sql`, then migrations `000_article_chunks_compat.sql` (when needed), `001_source_documents.sql`, `002_llm_failure_identity.sql`, `003_youtube_channel_registry.sql`, and `004_authorized_transcripts.sql` to that disposable database.
3. Create an explicit connection dictionary in the manual Python session. The adapter refuses a database name without `test` or `disposable` in its name:

```python
test_db = {
    "host": "127.0.0.1",
    "port": 55442,
    "dbname": "egypt_transcript_pipeline_test",
    "user": "transcript_test",
    "password": "<test-only password>",
}
```

Do not read `.env`, call `get_db_config()`, or use an application connection object for this workflow. Keep credentials out of JSON records and source control.

## Direct Python stages

```python
from src.transcript_ingestion import (
    load_authorized_transcript_file,
    analyze_authorized_transcript,
    persist_authorized_transcript,
)
from src.rag_engine import sync_rag_chunks_and_embeddings

bundle = load_authorized_transcript_file("path/to/rights-holder-transcript.json")
analysis = analyze_authorized_transcript(bundle)  # existing Qwen pipeline; requires ANALYZE
persist_authorized_transcript(
    bundle, analysis, db_config=test_db, retention_policy="indefinite"
)
sync_rag_chunks_and_embeddings(db_config=test_db)
```

Persistence transactionally reuses existing Gold article, entity, event, impact, issue, and chunk tables. Transcript text and segment timestamps remain in additive transcript tables; `summary_generated` continues through the existing Gold merge. Repeated loads use the stable video ID, grant reference, and transcript hash. Expired, revoked, restricted, or retention-expired grants are excluded from indexing/retrieval. Retention expiry currently gates use; automated physical purge is intentionally not implemented.

Run offline tests with `.venv\Scripts\python.exe -m unittest tests.test_transcript_ingestion_unittest -v`. Existing manual newspaper ingestion and API operation remain documented in [manual_workflow.md](manual_workflow.md). Airflow remains deferred.
