# Egypt-focused Arabic news YouTube channel research

Research-only working package. It does not change or connect to the Egypt News RAG application.

## Files

- `egypt_arabic_news_youtube_research.xlsx` — 50-row provisional ranking, 52-row exploratory inventory, category/ownership/country breakdowns, methodology, open API/licensing questions, and source bibliography.
- `candidate_inventory.csv` — flat copy of the full inventory for review or filtering.
- `methodology_and_findings.pdf` — concise scope, scoring, findings, limits, and core sources.
- `build_deliverables.py` — standard-library-only builder for the workbook and report.

## Verification status

This is a discovery and screening snapshot, not a fully verified final top 50. Only 17 of the 52 inventory rows have a direct candidate YouTube URL and 11 include a channel ID. These are discovery leads; the IDs and URLs were not checked through the YouTube Data API or a direct YouTube page review. Official cross-link evidence is incomplete for most candidates. A blank channel URL means the account identity was not verified in this pass. Provisional ranking scores and publishing activity are not audited measurements.

The ranking formula uses the requested weights: Egypt relevance 30%, breadth 20%, publishing activity 20%, Egypt geographic coverage 15%, and credibility/ownership evidence 15%. Each dimension is scored 1–5, then multiplied by 20. Subscriber counts are excluded.

## Research boundaries

No YouTube pages were opened or scraped. No API request was made. No videos, audio, captions, transcripts, summaries, embeddings, model training, derived analytics, or API data aggregation were created or collected. Search-index snippets were used only for discovery and explicitly marked as such. No permissions are inferred from public availability.

## Review before use

The rows are not an ingestion allowlist. Complete official channel-to-publisher verification, channel ID confirmation through authorized means, systematic recent-publishing checks, current ownership research, governorate-level coverage checks, and legal/platform-policy review before any implementation decision. The spreadsheet lists the unresolved API, ownership, copyright, caption, licensing, retention, aggregation and AI-processing questions.

To rebuild in this environment, use the repository's existing Python interpreter without installing dependencies:

```powershell
.\.venv\Scripts\python.exe research\youtube_channel_scope\build_deliverables.py
```
