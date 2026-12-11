# Egypt-focused YouTube source discovery architecture

## Scope

The Core 50 is a monitoring shortlist for channels with recurring Egypt-related coverage. It is not a hard retrieval allowlist: relevant documents from other discovered channels may be retrieved when they are indexed and independently pass the applicable rights, transcript, and evidence checks.

Discovery uses two complementary paths:

1. **Publisher-first:** organizations, newspapers, broadcasters, agencies, journalists, independent creators, and local reporting leads are entered from independently researched sources. Existing `candidate_inventory.csv` is the initial seed set.
2. **Video-first:** explicitly requested YouTube Data API `search.list` queries identify relevant video leads. The result includes the video ID and the channel ID/title supplied by YouTube. These are discovery leads, not proof of identity, ownership, editorial reliability, or transcript permission.

The two paths are deliberately not automatically merged into one trusted registry. A human/research process must resolve a video-first lead against independent evidence before it becomes a durable research-registry record. API search results remain in a separate short-lived cache.

## Separate assessments

Do not collapse these concepts into one `verified` flag:

- **Identity:** does this exact channel ID resolve to the channel being discussed?
- **Affiliation:** is an organization/parent relationship evidenced, reported, unknown, or not applicable?
- **Source type:** broadcaster, newspaper/digital publisher, news agency, independent journalist, local creator, individual/public-interest source, etc.
- **Reliability:** what does independent evidence show about sourcing, corrections, editorial transparency, and original reporting?
- **Coverage:** Egypt relevance, governorate/regional coverage, language, and topics.
- **Rights:** what operations are authorized for a particular transcript/audio asset? This is separate from channel identity and reliability.

Independent journalists and local creators do not need publisher affiliation to be eligible as candidate sources. A channel must not be labelled official or publisher-owned without evidence supporting that exact relationship.

## Core 50 scoring (Phase 2 design; not yet implemented)

Proposed weights, to be applied only to documented, independently assessed evidence:

| Dimension | Weight |
|---|---:|
| Egypt relevance | 25% |
| Editorial/source reliability | 25% |
| Geographic diversity and coverage | 15% |
| Original reporting | 15% |
| Topic breadth | 10% |
| Arabic/Egypt audience relevance | 10% |

Each dimension should be rated 1–5 with evidence references and an assessment date. Missing dimensions remain missing; do not silently treat missing evidence as a low score or as a high score. Do not publish a final rank until minimum evidence coverage is met. Use diversity constraints so the Core 50 is not dominated by national broadcasters: reserve configurable capacity for regional/local sources, independent journalists, and specialist reporting.

Do **not** use YouTube API data such as views, subscriber counts, video counts, likes, or cross-channel aggregates to derive ranking scores or analytics. The YouTube Developer Policies restrict API Data aggregation and derived metrics. API search results are used for discovery only. The selection score is based on separately documented editorial research, not API metrics.

## Retrieval is separate from monitoring

- **Monitoring rank:** which Core 50 channels receive routine metadata polling.
- **Video relevance rank:** which indexed videos match a specific user question.
- **Transcript segment rank:** which authorized transcript passages best support an answer.

Retrieval can consider eligible indexed content outside the Core 50. Relevance, date, geography, transcript authorization, source evidence, and event deduplication matter more than channel popularity.

## API quota and retention

Use `search.list` only for bounded, explicit discovery or recovery; do not call it for every chatbot question. It has a separate daily call bucket (default 100 calls/day); each page is another request. Routine monitoring of a known channel should use its uploads playlist with `playlistItems.list`, followed by batched `videos.list` metadata retrieval, subject to quota and policy checks. See the official [quota calculator](https://developers.google.com/youtube/data/determine_quota_cost).

The implementation stores video-first API search results separately from the research registry and gives each cache record an expiry timestamp no later than 30 days. Expired records are purged by the discovery command. Keep the API cache limited to the metadata fields needed for discovery; do not put API search results in Gold, transcripts, embeddings, or RAG.

YouTube Developer Policies also restrict aggregation and creation of derived data/metrics from API Data, and prohibit scraping YouTube applications or downloading audiovisual content without prior written approval. Review the [Developer Policies](https://developers.google.com/youtube/terms/developer-policies) before productizing this flow.

## Phase 1 implementation status

Implemented in the repository:

- Normalizes the existing publisher-first candidate CSV into a richer, file-based research inventory.
- Separates identity, affiliation, source type, and reliability status.
- Leaves every candidate requiring review; it does not approve or enable ingestion.
- Provides an explicit video-first `search.list` helper and CLI option.
- Stores video-first search results in a separate API cache with a 30-day expiry.
- Does not connect to PostgreSQL, apply migrations, load transcripts, or modify the newspaper pipeline.

Not yet implemented:

- Broad discovery adapters for multiple independent directories/search providers.
- Evidence collection and confidence assessment automation.
- Final Core 50 scoring/selection and diversity constraints.
- Batch metadata polling for the selected monitoring set.
- Cohere transcription and audio authorization workflow.
