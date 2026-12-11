# Authorized local YouTube transcript workflow

This workflow accepts only a transcript file supplied locally by a person who
has documented permission to retain and use it. Metadata is read from the
existing, expiring `data/youtube_api_metadata` cache. No command in this path
contacts YouTube or a transcription provider.

## One-video process

1. Confirm the relevant video is present in the current local metadata cache.
2. Register its metadata identity only:

   ```powershell
   python scripts/authorized_transcript.py register --video-id VIDEO_ID
   ```

   This inserts/refreshes `content_sources` and `source_documents`; it creates
   no authorization grant. A trusted rights reviewer must record a reviewed
   row in `document_permissions` for the returned source document ID. The
   reviewed grant must allow `retain`, `embed`, `retrieve`, `display`, and
   `aggregate`, include its documented basis, license/evidence reference and
   retention policy, and remain active.

3. Supply the locally provided `.txt` (explicit `start --> end` blocks or
   `N seconds:` start-only blocks), `.srt`,
   or `.vtt` file and the exact reviewed grant reference:

   ```powershell
   python scripts/authorized_transcript.py ingest --video-id VIDEO_ID --file .\authorized-transcript.vtt --grant-reference GRANT_REFERENCE
   ```

   TXT range timestamps may use comma/dot decimal fractions, for example
   `00:01:02.300 --> 00:01:04.000`. Start-only timestamps such as `9 seconds:`
   preserve the supplied offset and store `end_ms` as NULL; the importer never
   infers an end time. Untimed text is rejected. The provenance
   `public_youtube_transcript_ui` identifies the public transcript interface
   as the text source, and does not establish permission. Apply migration 006
   before ingesting start-only segments or storing this provenance. Import is
   idempotent by transcript SHA-256; replacement versions retain old transcript
   records but only the latest version is active. The code inserts a minimal
   Gold article anchor only when absent; it refuses to alter an article row
   already associated with a different source document.

4. Generate embeddings for only this video's authorized transcript:

   ```powershell
   python scripts/authorized_transcript.py index --video-id VIDEO_ID
   ```

   This uses the configured local embedding function on explicit invocation,
   writes `transcript_evidence` chunks with timestamps, and does not invoke the
   Gold loader or its global sync. Retrieval excludes YouTube article-summary
   chunks; YouTube search results based on metadata remain in their separately
   labeled metadata-only section.

## Review checks

After indexing, inspect only the selected video and verify every segment has a
non-null embedding and active transcript ID:

```sql
SELECT sd.source_item_id, dt.id AS transcript_id, dt.is_active,
       COUNT(s.id) AS segments,
       COUNT(ac.id) FILTER (WHERE ac.is_active) AS active_chunks,
       COUNT(ac.id) FILTER (WHERE ac.is_active AND ac.embedding IS NOT NULL) AS embedded_chunks
FROM source_documents sd
JOIN document_transcripts dt ON dt.source_document_id = sd.id
JOIN document_transcript_segments s ON s.transcript_id = dt.id
LEFT JOIN analyzed_articles aa ON aa.source_document_id = sd.id
LEFT JOIN article_chunks ac ON ac.article_id = aa.id AND ac.transcript_id = dt.id
WHERE sd.source_type = 'youtube' AND sd.source_item_id = 'VIDEO_ID'
GROUP BY sd.source_item_id, dt.id, dt.is_active
ORDER BY dt.is_active DESC, dt.id DESC;
```

Then search through the existing chatbot with a specific phrase from the
authorized transcript. Confirm the source says YouTube, shows the channel and
publication date, links to the original video at the retrieved timestamp, and
quotes only the indexed transcript evidence.

Migration `006_public_youtube_transcript_ui.sql` is additive and is not applied
by these commands. The existing schema contains the transcript, segment,
permission, source identity, ingestion-run, and timestamped chunk fields used
here. The optional `TranscriptionProvider` protocol is only a type contract;
it has no URL, SDK, network code, or default implementation.
