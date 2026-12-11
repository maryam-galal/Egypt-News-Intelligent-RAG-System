# Unified source document architecture

## Current implementation

The current newspaper flow remains `scraper.py` → `transform.py` → `llm_analyzer.py` → Gold JSON → `db_loader.py`. `analyze_single_article()` accepts the existing article dictionary (`canonical_url`, `source_name`, `title`, `published_at`, `article_text`) and returns the existing Gold result fields, including `summary_generated`. `gold_features.py` continues to build event clusters/digests/alerts, and `rag_engine.py` continues to build and query the existing `article_chunks` embeddings. The API and frontend still query those article/RAG paths.

Migration `001_source_documents.sql` already added shared source identity (`content_sources`, `source_documents`), permission metadata, ingestion-run records, and the optional `analyzed_articles.source_document_id` link. Existing newspaper records and fields remain in place. This design does not copy `summary_generated` into another table.

## Shared interface prepared

`src/documents.py` defines a source-neutral `SourceDocument`, `DocumentText`, `EvidenceReference`, explicit text provenance, processing statuses, permission operations/grants, and protocols for source acquisition, analysis, and retrieval. `to_legacy_article_input()` adapts permitted source text into the existing analyzer input shape. `analyze_permitted_document()` gates the shared analyzer contract, `RetrievedDocument` gives the single retrieval interface a common hit type, and `citation_for()` preserves each source's original URL. Newspaper inputs continue without a new grant requirement. YouTube inputs fail closed unless a matching, active grant explicitly permits `analyze`; other operations such as retain, embed, retrieve, display, and aggregate require their own grants. Source names passed as strings are normalized to the enum before these checks, avoiding a type-based authorization bypass.

The interface separates source-specific acquisition from shared analysis and retrieval contracts. The existing `analyze_single_article()`, `run_gold_analysis_batch()`, `run_gold_features_pipeline()`, and `sync_rag_chunks_and_embeddings()` remain the newspaper implementations. No second RAG engine or chatbot has been added, and no existing endpoint/frontend behavior has changed.

## Future permitted-source path

1. A source-specific adapter discovers a `SourceDocument` and its original URL/ID.
2. It produces a `DocumentText` only where rights permit, and attaches provenance, evidence, language, and the corresponding permission grant reference.
3. The shared analyzer receives the normalized analyzer input after an `ANALYZE` permission check.
4. Source-aware persistence links Gold analysis to `source_documents` while retaining article compatibility and source provenance.
5. One retrieval/chat path queries permitted indexed documents from all enabled sources and returns each original URL.

The registry migration (`003_youtube_channel_registry.sql`) stores research metadata only. It is separate from both API data storage and `source_documents`. `api_ingestion_enabled` defaults false and does not itself authorize API access or content processing.

## YouTube implementation status (current repository snapshot)

A metadata-only YouTube Data API collector now exists in `src/youtube_api_metadata.py` and `scripts/collect_youtube_metadata.py`. It resolves uploads playlists, reads playlist items, fetches video metadata in batches, and stores per-channel metadata separately with a 30-day expiry. It does not acquire captions, transcripts, audio, or video.

Phase 1 source discovery now exists in `src/youtube_source_discovery.py` and `scripts/discover_youtube_sources.py`. It normalizes the independent research inventory (publisher-first) and offers explicit, bounded `search.list` video-first discovery. Video-first API results remain in a separate short-lived cache and are not merged into the research registry or used for channel scoring.

Authorized transcript validation and persistence preparation exist in `src/transcript_ingestion.py` and migrations 004–005. This does not mean that any real creator audio/transcript rights have been obtained, that a trusted authorization-review workflow is operational, or that Cohere/audio acquisition is implemented. No ASR provider client is present.

The existing shared RAG path contains source-aware eligibility/retrieval and video citation support, but a complete real-data end-to-end YouTube chatbot flow has not been verified. Do not infer that metadata-only videos are transcript evidence.

No page scraping or audiovisual downloading is implemented. Cross-owner API analytics and metrics derived from YouTube API Data are not part of this design. The API cache, independent research registry, transcript/rights records, Gold analysis, and RAG index must remain separate, preserving `analyzed_articles.summary_generated`, current newspaper paths, current API responses, the existing chatbot, and the existing hybrid RAG engine.
