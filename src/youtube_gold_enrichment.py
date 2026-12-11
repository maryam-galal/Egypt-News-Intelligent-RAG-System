"""Transcript-only Gold LLM enrichment for indexed YouTube videos.

Analyzes validated, active YouTube transcripts with the same Gold LLM analyzer
used for newspapers so verified video news also populates structured entities,
events, governorate locations (3D Egypt map), issues, and country impacts.

Strict evidence isolation guarantees:
- Input text is assembled EXCLUSIVELY from active ``transcript_evidence`` chunks
  (never from video titles, descriptions, or channel metadata).
- Videos without a real active transcript (>= MIN_TRANSCRIPT_CHARS) are skipped.
- Writes ONLY to ``analyzed_articles`` (linked via ``source_document_id``) and
  its Gold child tables (entities, events/locations, issues, country impacts).
- NEVER modifies ``article_chunks`` so RAG retrieval remains 100% timestamped
  ``transcript_evidence`` with full provenance.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, Mapping

import psycopg2
from psycopg2.extras import RealDictCursor

from src.db_loader import (
    _replace_country_impacts,
    _replace_entities,
    _replace_issues,
    _upsert_article,
    _upsert_event,
    get_db_config,
)

logger = logging.getLogger("egypt_news.youtube_gold_enrichment")

MIN_TRANSCRIPT_CHARS = 80
MAX_TRANSCRIPT_CHARS = 7000


def _iso_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    text = str(value).strip()
    return text or None


def build_gold_input_from_transcript(video_row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Build a Gold analyzer payload strictly from validated transcript evidence."""
    transcript_text = str(video_row.get("transcript_text") or "").strip()
    if len(transcript_text) < MIN_TRANSCRIPT_CHARS:
        return None
    canonical_url = str(video_row.get("canonical_url") or "").strip()
    if not canonical_url:
        video_id = str(video_row.get("source_id") or video_row.get("video_id") or "").strip()
        if not video_id:
            return None
        canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    return {
        "canonical_url": canonical_url,
        "source_name": str(video_row.get("source_name") or "يوتيوب").strip(),
        "title": str(video_row.get("title") or "").strip(),
        "published_at": _iso_or_none(video_row.get("published_at")),
        "category": str(video_row.get("category") or "أخبار عامة").strip(),
        "content": transcript_text[:MAX_TRANSCRIPT_CHARS],
    }


def fetch_pending_youtube_videos_for_gold(
    conn,
    *,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Select indexed YouTube videos with active transcript_evidence not yet Gold-analyzed."""
    if limit <= 0:
        return []
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(
            """
            SELECT
                sd.id AS source_document_id,
                sd.source_id,
                sd.canonical_url,
                sd.source_name,
                sd.title,
                sd.published_at,
                STRING_AGG(ac.chunk_text, E'\n' ORDER BY ac.chunk_index ASC) AS transcript_text,
                COUNT(ac.id) AS chunk_count
            FROM source_documents sd
            JOIN document_transcripts dt
              ON dt.source_document_id = sd.id
             AND dt.is_active = TRUE
            JOIN article_chunks ac
              ON ac.source_document_id = sd.id
             AND ac.transcript_id = dt.id
             AND ac.chunk_type = 'transcript_evidence'
             AND COALESCE(ac.is_active, TRUE) = TRUE
            LEFT JOIN analyzed_articles aa
              ON aa.source_document_id = sd.id
            WHERE sd.source_type = 'youtube'
              AND (aa.id IS NULL OR COALESCE(aa.analysis_status, '') <> 'completed')
            GROUP BY sd.id, sd.source_id, sd.canonical_url, sd.source_name, sd.title, sd.published_at
            HAVING LENGTH(STRING_AGG(ac.chunk_text, E'\n' ORDER BY ac.chunk_index ASC)) >= %s
            ORDER BY sd.published_at DESC NULLS LAST, sd.id DESC
            LIMIT %s
            """,
            (MIN_TRANSCRIPT_CHARS, int(limit)),
        )
        return [dict(row) for row in cur.fetchall()]


def persist_youtube_gold_analysis(
    cur,
    *,
    source_document_id: int,
    analyzed: Mapping[str, Any],
) -> dict[str, int]:
    """Persist Gold analysis for a YouTube video without modifying article_chunks."""
    article_payload = {
        "canonical_url": str(analyzed["canonical_url"]),
        "source_name": str(analyzed.get("source_name") or "يوتيوب"),
        "title": str(analyzed.get("title") or ""),
        "published_at": analyzed.get("published_at"),
        "discussion_date": analyzed.get("discussion_date"),
        "category": str(analyzed.get("category") or "أخبار عامة"),
        "tone": str(analyzed.get("tone") or "غير محدد"),
        "summary_generated": str(analyzed.get("summary_generated") or ""),
        "analysis_status": "completed",
    }
    article_id = _upsert_article(
        cur,
        article_payload,
        source_document_id=int(source_document_id),
    )
    entities_count = _replace_entities(cur, article_id, list(analyzed.get("entities") or []))
    impacts_count = _replace_country_impacts(
        cur, article_id, list(analyzed.get("country_impacts") or [])
    )
    events_count, locations_count = _upsert_event(cur, article_id, analyzed.get("event"))
    issues_count = _replace_issues(cur, article_id, list(analyzed.get("issues") or []))
    return {
        "article_id": int(article_id),
        "entities": int(entities_count),
        "country_impacts": int(impacts_count),
        "events": int(events_count),
        "locations": int(locations_count),
        "issues": int(issues_count),
    }


def enrich_indexed_youtube_videos_to_gold(
    *,
    max_videos: int = 10,
    db_config: Mapping[str, Any] | None = None,
    analyzer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Enrich up to ``max_videos`` indexed YouTube videos into the Gold layer."""
    stats: dict[str, Any] = {
        "selected": 0,
        "enriched": 0,
        "skipped": 0,
        "failed": 0,
        "entities": 0,
        "locations": 0,
        "issues": 0,
        "errors": [],
    }
    if max_videos <= 0:
        return stats

    if analyzer is None:
        from src.llm_analyzer import analyze_single_article as _default_analyzer

        analyze_fn = _default_analyzer
    else:
        analyze_fn = analyzer

    cfg = dict(db_config or get_db_config())
    with psycopg2.connect(**cfg, connect_timeout=10) as conn:
        conn.set_client_encoding("UTF8")
        pending = fetch_pending_youtube_videos_for_gold(conn, limit=max_videos)
        stats["selected"] = len(pending)

        for row in pending:
            payload = build_gold_input_from_transcript(row)
            if payload is None:
                stats["skipped"] += 1
                continue
            try:
                analyzed = analyze_fn(payload)
                if not isinstance(analyzed, Mapping) or analyzed.get("analysis_status") == "failed":
                    stats["failed"] += 1
                    stats["errors"].append(f"{row.get('source_id')}: analyzer_failed")
                    continue
                merged = {
                    **payload,
                    **dict(analyzed),
                    "canonical_url": payload["canonical_url"],
                }
                with conn.cursor() as cur:
                    counts = persist_youtube_gold_analysis(
                        cur,
                        source_document_id=int(row["source_document_id"]),
                        analyzed=merged,
                    )
                conn.commit()
                stats["enriched"] += 1
                stats["entities"] += counts["entities"]
                stats["locations"] += counts["locations"]
                stats["issues"] += counts["issues"]
            except Exception as exc:
                conn.rollback()
                stats["failed"] += 1
                msg = f"{row.get('source_id')}: {type(exc).__name__}: {exc}"
                stats["errors"].append(msg[:300])
                logger.warning("YouTube Gold enrichment failed for %s: %s", row.get("source_id"), exc)

    return stats


__all__ = [
    "MIN_TRANSCRIPT_CHARS",
    "build_gold_input_from_transcript",
    "enrich_indexed_youtube_videos_to_gold",
    "fetch_pending_youtube_videos_for_gold",
    "persist_youtube_gold_analysis",
]
