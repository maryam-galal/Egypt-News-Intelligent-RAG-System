"""Read-only overview data for the redesigned YouTube operations page.

The page must explain the difference between a discovered candidate, an
acquisition record, an extracted transcript, an indexed transcript, and a
transcript that retrieval can actually use.  One query set produces those
stages plus the most recent operations so the dashboard never guesses.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

from psycopg2.extras import RealDictCursor


def _rows(conn, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(sql, params)
        return [dict(row) for row in cur.fetchall()]


def _table_exists(conn, table: str) -> bool:
    rows = _rows(
        conn,
        "SELECT 1 FROM information_schema.tables "
        "WHERE table_schema = 'public' AND table_name = %s",
        (table,),
    )
    return bool(rows)


def _column_exists(conn, table: str, column: str) -> bool:
    rows = _rows(
        conn,
        "SELECT 1 FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = %s AND column_name = %s",
        (table, column),
    )
    return bool(rows)


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _mark_approval_expiry(
    approvals: list[dict[str, Any]],
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Add a read-only display status for pending approvals past expiry.

    Expiry is computed at read time so historical rows are never rewritten.
    An expired request never started discovery; the badge must not imply that
    it is still waiting for the user.
    """
    current = now or datetime.now(timezone.utc)
    for approval in approvals:
        status = str(approval.get("status") or "")
        expires_at = approval.get("expires_at")
        expired = False
        if status == "pending" and isinstance(expires_at, datetime):
            expires_utc = (
                expires_at.astimezone(timezone.utc)
                if expires_at.tzinfo
                else expires_at.replace(tzinfo=timezone.utc)
            )
            expired = expires_utc < current
        approval["display_status"] = "expired" if expired else status
        approval["expired"] = expired
    return approvals


def build_youtube_overview(conn) -> dict[str, Any]:
    """Return funnel, transcript, channel, and recent-operation data."""
    result: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "funnel": {
            "candidates": 0,
            "candidates_registered": 0,
            "candidates_skipped": 0,
            "candidates_failed": 0,
            "acquisition_records": 0,
            "metadata_only": 0,
            "transcripts_acquired": 0,
            "indexed": 0,
            "retrievable": 0,
        },
        "transcripts": {
            "active": 0,
            "captions": 0,
            "audio_asr": 0,
            "with_timestamps": 0,
            "active_chunks": 0,
            "embedded_chunks": 0,
        },
        "candidate_statuses": {},
        "acquisition_statuses": {},
        "recent_candidates": [],
        "recent_acquisitions": [],
        "recent_runs": [],
        "recent_approvals": [],
        "top_channels": [],
        "notices": [],
    }

    if not _table_exists(conn, "youtube_discovery_candidates"):
        result["notices"].append("جدول المرشحين غير موجود؛ شغّل تهيئة مخطط يوتيوب.")
        return _jsonable(result)

    candidate_counts = {
        str(row["status"] or "unknown"): int(row["count"])
        for row in _rows(
            conn,
            "SELECT status, COUNT(*) AS count FROM youtube_discovery_candidates GROUP BY status",
        )
    }
    result["candidate_statuses"] = candidate_counts
    result["funnel"]["candidates"] = sum(candidate_counts.values())
    result["funnel"]["candidates_registered"] = candidate_counts.get("registered", 0)
    result["funnel"]["candidates_skipped"] = candidate_counts.get("skipped", 0)
    result["funnel"]["candidates_failed"] = candidate_counts.get("failed", 0)

    result["recent_candidates"] = _rows(
        conn,
        """SELECT video_id, title, channel_title, published_at, status,
                  status_reason, relevance_score, first_seen_at, video_url
             FROM youtube_discovery_candidates
            ORDER BY first_seen_at DESC NULLS LAST, id DESC
            LIMIT 12""",
    )

    if _table_exists(conn, "youtube_video_acquisitions"):
        acquisition_counts = {
            str(row["status"] or "unknown"): int(row["count"])
            for row in _rows(
                conn,
                "SELECT status, COUNT(*) AS count FROM youtube_video_acquisitions GROUP BY status",
            )
        }
        result["acquisition_statuses"] = acquisition_counts
        result["funnel"]["acquisition_records"] = sum(acquisition_counts.values())
        result["funnel"]["metadata_only"] = acquisition_counts.get("metadata_only", 0)
        result["funnel"]["indexed"] = acquisition_counts.get("indexed", 0)

        totals = _rows(
            conn,
            """SELECT
                   COUNT(*) AS total,
                   COUNT(*) FILTER (WHERE transcript_acquired) AS transcripts_acquired,
                   COUNT(*) FILTER (WHERE rag_indexed) AS rag_indexed,
                   COUNT(*) FILTER (WHERE transcript_has_timestamps) AS with_timestamps,
                   COUNT(*) FILTER (WHERE acquisition_method = 'youtube_caption') AS captions,
                   COUNT(*) FILTER (WHERE acquisition_method = 'cohere') AS cohere,
                   COUNT(*) FILTER (WHERE transcript_acquired AND NOT COALESCE(rag_indexed, FALSE)) AS acquired_not_indexed
                 FROM youtube_video_acquisitions""",
        )[0]
        result["funnel"]["transcripts_acquired"] = int(totals.get("transcripts_acquired") or 0)
        result["transcripts"]["with_timestamps"] = int(totals.get("with_timestamps") or 0)

        result["recent_acquisitions"] = _rows(
            conn,
            """SELECT video_id, channel_name, title, published_at, status,
                      status_reason, acquisition_method, transcript_acquired,
                      transcript_indexed, rag_indexed, transcript_has_timestamps,
                      last_error, updated_at
                 FROM youtube_video_acquisitions
                ORDER BY updated_at DESC NULLS LAST, id DESC
                LIMIT 12""",
        )

        result["top_channels"] = _rows(
            conn,
            """SELECT COALESCE(NULLIF(channel_name, ''), 'قناة غير محددة') AS channel_name,
                      COUNT(*) AS total,
                      COUNT(*) FILTER (WHERE transcript_acquired) AS transcripts,
                      COUNT(*) FILTER (WHERE rag_indexed) AS indexed,
                      MAX(updated_at) AS last_seen_at
                 FROM youtube_video_acquisitions
                GROUP BY 1
                ORDER BY indexed DESC, transcripts DESC, total DESC
                LIMIT 8""",
        )

    if _table_exists(conn, "document_transcripts"):
        transcript_totals = _rows(
            conn,
            """SELECT
                   COUNT(*) AS active,
                   COUNT(*) FILTER (
                       WHERE provenance IN ('youtube_manual_caption', 'youtube_auto_caption',
                                            'youtube_public_transcript_ui')
                   ) AS captions,
                   COUNT(*) FILTER (
                       WHERE provenance = 'asr_from_public_audio'
                          OR acquisition_method = 'cohere'
                   ) AS audio_asr,
                   COUNT(*) FILTER (WHERE timestamps_available) AS with_timestamps
                 FROM document_transcripts
                WHERE is_active""",
        )[0]
        result["transcripts"]["active"] = int(transcript_totals.get("active") or 0)
        result["transcripts"]["captions"] = int(transcript_totals.get("captions") or 0)
        result["transcripts"]["audio_asr"] = int(transcript_totals.get("audio_asr") or 0)
        result["transcripts"]["with_timestamps"] = max(
            result["transcripts"]["with_timestamps"],
            int(transcript_totals.get("with_timestamps") or 0),
        )

    if _table_exists(conn, "article_chunks") and _column_exists(conn, "article_chunks", "transcript_id"):
        chunk_totals = _rows(
            conn,
            """SELECT COUNT(*) AS active_chunks,
                      COUNT(*) FILTER (
                          WHERE embedding IS NOT NULL AND array_length(embedding, 1) > 0
                      ) AS embedded_chunks
                 FROM article_chunks
                WHERE is_active AND transcript_id IS NOT NULL""",
        )[0]
        result["transcripts"]["active_chunks"] = int(chunk_totals.get("active_chunks") or 0)
        result["transcripts"]["embedded_chunks"] = int(chunk_totals.get("embedded_chunks") or 0)
        # Retrievable counts transcripts with at least one active, embedded chunk,
        # not raw chunks, so the funnel stays comparable to the other stages.
        retrievable_totals = _rows(
            conn,
            """SELECT COUNT(DISTINCT transcript_id) AS retrievable_transcripts
                 FROM article_chunks
                WHERE is_active
                  AND transcript_id IS NOT NULL
                  AND embedding IS NOT NULL
                  AND array_length(embedding, 1) > 0""",
        )[0]
        result["transcripts"]["retrievable"] = int(
            retrievable_totals.get("retrievable_transcripts") or 0
        )
        result["funnel"]["retrievable"] = result["transcripts"]["retrievable"]

    if _table_exists(conn, "youtube_discovery_runs"):
        result["recent_runs"] = _rows(
            conn,
            """SELECT run_id, mode, status, started_at, finished_at,
                      keywords_selected, api_requests, candidates_found,
                      candidates_registered, candidates_skipped,
                      acquisitions_attempted, acquisitions_indexed,
                      acquisitions_reused, acquisitions_failed, errors
                 FROM youtube_discovery_runs
                ORDER BY started_at DESC NULLS LAST, id DESC
                LIMIT 8""",
        )
        stale_cutoff = datetime.now(timezone.utc) - timedelta(hours=2)
        stale_notice_added = False
        for run in result["recent_runs"]:
            status = str(run.get("status") or "")
            started_at = run.get("started_at")
            is_stale = False
            if status in {"discovering", "running"} and isinstance(started_at, datetime):
                started_utc = (
                    started_at.astimezone(timezone.utc)
                    if started_at.tzinfo
                    else started_at.replace(tzinfo=timezone.utc)
                )
                is_stale = started_utc < stale_cutoff
            run["display_status"] = "interrupted" if is_stale else status
            run["stale"] = is_stale
            if is_stale and not stale_notice_added:
                result["notices"].append(
                    "توجد دورة اكتشاف سابقة لم تُسجل لها نهاية؛ عُرضت كغير مكتملة. "
                    "راجع سجلات Airflow قبل إعادة تشغيلها."
                )
                stale_notice_added = True

    if _table_exists(conn, "rag_discovery_approvals"):
        has_window = _column_exists(conn, "rag_discovery_approvals", "date_window")
        window_sql = "date_window" if has_window else "NULL AS date_window"
        approval_rows = _rows(
            conn,
            f"""SELECT id, question, status, created_at, decided_at, completed_at,
                       expires_at, error, {window_sql}
                  FROM rag_discovery_approvals
                 ORDER BY created_at DESC NULLS LAST, id DESC
                 LIMIT 8""",
        )
        result["recent_approvals"] = _mark_approval_expiry(approval_rows)

    if not result["recent_runs"]:
        result["notices"].append("لا توجد دورات اكتشاف مجدولة مسجلة بعد.")
    if result["funnel"]["candidates"] and not result["funnel"]["retrievable"]:
        result["notices"].append("توجد فيديوهات مرشحة لكن لا توجد أجزاء نصية مفهرسة قابلة للاسترجاع.")

    return _jsonable(result)


__all__ = ["build_youtube_overview"]
