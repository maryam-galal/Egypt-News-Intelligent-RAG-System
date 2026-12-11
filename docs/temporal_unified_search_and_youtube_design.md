# Temporal unified search and YouTube discovery design

## Phase 4 safety fixes and temporal foundation

The existing chatbot remains the only chatbot and `hybrid_retrieve()` remains the shared newspaper/video retrieval engine. Default substantive questions go through the shared RAG path. Newspaper-only fast paths are available only when a caller explicitly asks for newspaper-only results.

`route_query_fast_path()` resolves relative and explicit calendar dates through `_resolve_temporal_filter()` using `Africa/Cairo`. `hybrid_retrieve()` applies the same inclusive date bounds to either `published_at`, `article_events.event_date`, or `analyzed_articles.discussion_date`, according to explicit query wording. No date means the full available indexed archive. Explicit historical windows do not relax to out-of-window results.

Migration `005_unified_temporal_safety.sql` is additive and is not applied by this change. It adds the discussion date, trusted grant review markers, transcript active-version state, and an active flag for chunks. Old transcript chunks remain physically stored but are ineligible after being marked inactive. A grant must already exist with `reviewed_by` and `reviewed_at`; the transcript importer cannot create or reactivate authorization. This requires a trusted, separately authenticated grant-review process before any future transcript import. Text fields alone are not identity proof.

Revoked, expired, unreviewed, or retention-expired video grants are excluded from the eligibility view and retrieval SQL. Default mixed-source responses are not cached. The chatbot revalidates cited video grants after generation and suppresses the complete answer if the grant check fails. This bounds the retrieval-to-response race but cannot provide an atomic lock across generation; permission revocation should also purge application process caches on change. No physical deletion is implemented.

Transcript citations carry a retrieved verbatim passage with its segment timestamp, channel, title, publication date, original video URL, and timestamp URL. Fast answer and fallback citation paths use the same evidence selector.

## Database and migration dependencies

1. Preserve the approved baseline (`summary_generated`, existing Gold tables, events, issues, entities, and RAG chunks).
2. Apply existing migrations 001 through 004 in order on a disposable test database first.
3. Review and separately apply migration 005; this code requires its columns for the new eligibility and chunk rules.
4. Provide a trusted process that creates/reviews permission grants. Import input is not an approval record.
5. New newspaper analysis may optionally supply `discussion_date`; existing articles with no discussion-date annotation remain NULL and are not falsely assigned publication dates.

No migration runs against an application database in this phase.

## YouTube discovery design (not implemented)

Maintain the researched channel registry independently from API-derived metadata. For each enabled and verified channel, resolve `contentDetails.relatedPlaylists.uploads` using `channels.list`; poll that uploads playlist using `playlistItems.list` with `maxResults=50`, persisted page tokens/checkpoint time, and stop after reaching the last seen video ID. Fetch metadata only for unseen IDs in batches of up to 50 with `videos.list`. Use `search.list` only for initial discovery or explicit recovery/backfill, never per chatbot question. A playlist item is only discovery metadata; it does not authorize transcript acquisition or AI processing.

Proposed cadence: every 60 minutes initially, configurable to 30 minutes after monitoring quota and policy review. For 50 channels, one uploads-playlist request each poll costs about 1,200 `playlistItems.list` calls/day at hourly polling or 2,400 at 30-minute polling. In a conservative case where every channel has one new video each poll, batch metadata requests in groups of 50, adding roughly 24 or 48 `videos.list` calls/day. Each extra playlist page costs another call. These are request counts/units under the currently documented calculator and must be rechecked in the project's Google Cloud quota console before launch. The general default quota is 10,000 units/day for most methods; `search.list` has a separate 100-call/day limit. `playlistItems.list`, `videos.list`, and channel lookups currently cost 1 unit each. Avoid statistics fields unless separately approved.

Store API metadata in a distinct short-lived API metadata layer with `observed_at`, `last_refreshed_at`, source owner/channel scope, and expiry. Refresh or delete non-exempt stored API data within 30 calendar days and keep user-facing API data current. Keep independently licensed transcript text, rights evidence, and transcript-derived analysis in separate tables with their own contract-based retention. Never infer caption text availability from a caption track listing: the captions list response omits caption contents; download requires OAuth and permission to edit the video. No page scraping, media download, caption download, ASR, or API client is implemented here.

## Trend intelligence boundaries

Potentially eligible, subject to contract/legal review:

- Newspaper-only topic, geographic discussion, and event coverage trends from existing licensed newspaper records.
- Separate YouTube coverage series from independently licensed/authorized transcript text when grants explicitly allow retain, analyze, embed, retrieve, display, and aggregate for that purpose.
- Distinct document counts and deduplicated event counts, each labeled as media coverage measures rather than real-world event frequency.
- Daily, weekly, and monthly buckets, with separate newspaper and licensed-transcript series for topics, geographic discussion, and deduplicated events. An event-count series must deduplicate the same reported event across documents and remain separate from the number of documents covering it.

Blocked pending explicit approval:

- Cross-channel/owner metrics derived from YouTube API data, including aggregated activity, rankings, derived scores, or statistics. Current YouTube developer policy restricts compiled/aggregated authorized API data to views available only to the content/channel owner or authorized representative; additional derived-metric permissions are reserved for audited and explicitly approved analytics use cases.
- Combining YouTube API metrics with newspaper or other-platform metrics without clear separation and policy review.
- Any trend, summary, embedding, transcript, or model training/processing derived from YouTube API metadata or video content without the relevant content-owner license and API-policy approval.

Never label article/video volume as the actual frequency of real-world events. Keep `published_at`, `event_date`, and `discussion_date` as separate dimensions and report the date basis.

## Verification and isolated tests

Unit tests use fixed dates and synthetic rows. For SQL integration, create a separate database with a conspicuous name such as `egypt_news_gold_loader_test`, an explicit isolated host/port/user/password, and verify `current_database()` before fixtures. Never call the loader without that explicit configuration. Apply migrations only to this disposable database. The current phase did not connect to any database. Run focused tests with:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_temporal_unified_search tests.test_chatbot_mocked_flow tests.test_transcript_ingestion_unittest tests.test_documents -v
```

## Official API and policy references

- [YouTube Data API quota calculator](https://developers.google.com/youtube/data/determine_quota_cost)
- [Channels resource and uploads playlist](https://developers.google.com/youtube/data/reference/rest/v3/channels)
- [Playlist items list](https://developers.google.com/youtube/data/reference/rest/v3/playlistItems/list)
- [Search list and publication-date parameters](https://developers.google.com/youtube/data/reference/rest/v3/search/list)
- [Captions resource](https://developers.google.com/youtube/data/reference/rest/v3/captions)
- [Captions download and authorization](https://developers.google.com/youtube/data/reference/rest/v3/captions/download)
- [YouTube API Services Developer Policies](https://developers.google.com/youtube/terms/developer-policies)
- [Developer Policy compliance guide](https://developers.google.com/youtube/terms/developer-policies-guide)
