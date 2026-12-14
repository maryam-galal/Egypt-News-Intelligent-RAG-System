# Architecture

This document maps the components of the Egypt news RAG system and describes
the main request flow. It complements [docs/DATA_FLOW.md](DATA_FLOW.md); for
operational setup see [docs/SETUP.md](SETUP.md).

## Design principles

1. **Egypt is the collection scope.** Evidence is Egypt-relevant only when it
   ties to Egypt as a location, an Egyptian entity/institution, or an
   internationally significant impact of Egypt. Incidental Cairo mentions,
   Egyptian publisher names, an Egyptian person mentioned in passing, a news
   category, or the word "Egypt" alone are not sufficient.
2. **Evidence gates the answer.** Retrieval relevance and answer-grade
   support are separate. An item is usable only if it passes quality,
   geographic, temporal, and evidence-coverage checks; the answer cites only
   usable items.
3. **Deterministic contracts for recurring question shapes.** Identity,
   weather, fuel-price, and gold-price questions have explicit evidence
   contracts so the answer never invents numbers, persons, or "today"
   facts that the archive does not establish.
4. **On-demand YouTube discovery is consent-gated and bounded.** It runs
   only when archive evidence is insufficient, and always ends with a
   mandatory second retrieval before an answer is returned.

## Components

| Area | Module(s) | Responsibility |
| --- | --- | --- |
| Newspaper scraping/transform | `src/scraper.py`, `src/transform.py`, `src/storage.py` | Discover newspaper sources, extract article pages, produce Bronze/Silver and model-input files. |
| LLM analysis | `src/llm_analyzer.py` | Local Ollama-compatible analysis (Qwen and multilingual paraphrase models). |
| Gold insights | `src/gold_features.py` | Story clusters, daily digest, alerts, issues, events, entities. |
| Database load | `src/db_loader.py` | Additive merge of Gold JSON into PostgreSQL; never deletes or truncates. |
| Telegram collection | `src/telegram_collector.py`, `src/telegram_mtproto.py` | Public `t.me/s/<handle>` collection, optional Telethon discovery/backfill/streaming, Gold analysis, and RAG indexing. |
| Telegram schedule | `dags/telegram_news_dag.py` | Bounded 15-minute public-channel collection pass (staggered from the newspaper scraper). |
| RAG engine | `src/rag_engine.py` | Hybrid retrieval (semantic + lexical), question routing, evidence assessment integration, answer generation, deterministic contracts, on-demand discovery orchestration. |
| Evidence assessment | `src/rag_evidence_assessment.py` | Question-term extraction, item quality/geo/date checks, coverage computation, `assess_evidence`. |
| Arabic query handling | `src/arabic_query.py`, `src/query_router.py` | Arabic normalization, intent routing, English-keyboard input conversion. |
| Retrieval trace | `src/rag_trace.py` | Structured trace logging (no secrets). |
| Date windows | `src/date_window.py` | Timeframe interpretation for questions. |
| YouTube metadata collection | `src/youtube_auto_collection.py`, `src/youtube_api_metadata.py` | Channel/video metadata via the YouTube Data API (metadata only). |
| YouTube channel registry | `src/youtube_registry_store.py`, `src/youtube_channel_scoring.py` | Channel registry, candidate inventory, reliability scoring. |
| YouTube source discovery | `src/youtube_source_discovery.py`, `src/youtube_keywords.py` | Query building from topic/entity/location/intent with diagnostics. |
| On-demand discovery | `src/youtube_on_demand_config.py`, `src/youtube_on_demand_discovery.py` | Env-driven config, search, ranking, acquisition limits, query-plan diagnostics. |
| Public transcript acquisition | `src/public_transcript_pipeline.py`, `src/youtube_public_transcript.py`, `src/transcript_acquisition_runner.py` | Public publisher/YouTube caption routes, `yt-dlp` audio download, FFmpeg chunking, optional Cohere transcription. |
| Cohere adapter | `src/cohere_audio_transcription.py`, `src/cohere_transcription_adapter.py` | Official Cohere transcription client; endpoint is configurable. |
| Authorized transcripts | `src/authorized_transcript_pipeline.py`, `src/transcript_ingestion.py` | Permission-backed transcript ingestion (explicit JSON only). |
| API | `api/app.py` | FastAPI service: RAG ask/conversation endpoints, YouTube registry/acquisition endpoints, overview endpoints. |
| Web UI | `web/` | Static frontend (RTL) for the API. |

## Main request flow

1. **Normalize and route** the question (`src/arabic_query.py`,
   `src/query_router.py`), resolve conversational follow-ups from
   conversation history.
2. **Retrieve** candidates from the archive using hybrid semantic/lexical
   search with configurable candidate pools, geographic and temporal
   filters, duplicate/syndication handling, and Egypt relevance guards
   (`hybrid_retrieve`, `src/rag_engine.py`). The public-text retrieval family
   includes both newspaper articles and Telegram channel posts; YouTube
   transcript evidence is retrieved separately and merged.
3. **Assess** evidence (`assess_evidence` in
   `src/rag_evidence_assessment.py`): item quality, location, date
   agreement, entity/claim/subject coverage, absence handling, and
   sufficiency.
4. **Generate** the answer in Arabic using the local Ollama-compatible LLM
   endpoint, constrained by retrieved evidence, source dates, and YouTube
   timestamps. Deterministic contracts (identity, weather, fuel, gold
   prices) override generic generation where the contract applies.
5. **On-demand YouTube discovery** (only when archive evidence is
   insufficient): build an explainable query plan, search, rank/filter,
   acquire transcripts within bounds, index them, then run a **mandatory
   second retrieval** and reassess before answering. See
   [docs/YOUTUBE_ON_DEMAND.md](YOUTUBE_ON_DEMAND.md).

## Key policy hooks (recently hardened)

- Weather questions: a nationwide forecast is accepted when the evidence
  establishes the Egyptian weather authority/region scope even if the
  literal word "مصر" is absent; pure forecast questions are not treated as
  numeric questions.
- Gold prices: hypothetical/forecast price mentions (conditional wording
  such as "لو الحرب ... ينزل لسعر 5,200") are excluded from explicit price
  extraction; explicit carat mentions outrank inferred ones, and the
  cited quote contains the actual reported figures.
- Transcript metadata headers are never quoted as evidence; only real
  transcript/summary text is used.

See `docs/KNOWN_LIMITATIONS.md` for what could not be verified live in this
environment.
