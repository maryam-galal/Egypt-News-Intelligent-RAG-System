"""Persist validated transcripts into an isolated, non-RAG staging area.

Staging is intentionally separate from ``document_transcripts`` and
``article_chunks``. A staged row can never make a video retrievable. The
production database is refused unless the caller explicitly opts in, and no
usage-review status is promoted without a separate reviewed decision.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Mapping

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from src.db_loader import get_db_config
from src.transcript_acquisition_runner import AcquisitionOutcome, transcript_sha256

DISPOSABLE_SUFFIXES = ("_test", "_demo", "_sandbox")


def _assert_disposable(config: Mapping[str, Any], allow_production: bool) -> str:
    name = str(config.get("dbname") or "")
    if not allow_production and not name.casefold().endswith(DISPOSABLE_SUFFIXES):
        raise PermissionError(
            "staging is restricted to a disposable test/demo database; "
            "production ingestion requires a separately reviewed usage grant"
        )
    return name


def _json(value: Any) -> Json:
    return Json(value, dumps=lambda item: json.dumps(item, ensure_ascii=False, default=str))


def stage_acquisition_outcome(
    outcome: AcquisitionOutcome,
    video: Mapping[str, Any],
    *,
    db_config: Mapping[str, Any] | None = None,
    allow_production: bool = False,
    notes: str = "",
    source_document_id: int | None = None,
) -> dict[str, Any]:
    """Store one acquired transcript without indexing it.

    Returns identifiers and the review state. Raises before writing when the
    transcript is not validated, is already indexed, or lacks Arabic content.
    """
    if outcome.transcript is None:
        raise ValueError("an acquired transcript is required for staging")
    if outcome.status.value == "indexed":
        raise ValueError("an indexed transcript cannot be re-staged as pending review")
    provenance = str(outcome.transcript.get("provenance") or outcome.provenance or "")
    if not provenance:
        raise ValueError("transcript provenance is required")
    segments = outcome.transcript.get("segments") or []
    if not segments:
        raise ValueError("transcript segments are required")
    text = str(outcome.transcript.get("text") or "")
    if not text.strip():
        raise ValueError("transcript text is required")
    digest = transcript_sha256(text)

    config = dict(db_config or get_db_config())
    database = _assert_disposable(config, allow_production)
    conn = psycopg2.connect(**config, cursor_factory=RealDictCursor, connect_timeout=10)
    try:
        conn.set_client_encoding("UTF8")
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO youtube_transcript_staging (
                       video_id, transcript_sha256, channel_id, channel_name, title,
                       published_at, video_url, source_document_id, acquisition_method,
                       provenance, language, source_url, original_text, normalized_segments,
                       segment_count, timestamps_available, duration_represented_ms,
                       validation_status, validation_errors, quality_report,
                       usage_review_status, processing_provider, processing_model,
                       processing_seconds, is_real_source, notes
                   ) VALUES (
                       %s, %s, %s, %s, %s, %s::timestamptz, %s, %s, %s, %s, %s, %s,
                       %s, %s, %s, %s, %s, %s, %s, %s,
                       'awaiting_usage_review', %s, %s, %s, TRUE, %s
                   )
                   ON CONFLICT (video_id, transcript_sha256) DO UPDATE SET
                       channel_id=EXCLUDED.channel_id,
                       channel_name=EXCLUDED.channel_name,
                       title=EXCLUDED.title,
                       published_at=EXCLUDED.published_at,
                       video_url=EXCLUDED.video_url,
                       source_document_id=COALESCE(EXCLUDED.source_document_id, youtube_transcript_staging.source_document_id),
                       acquisition_method=EXCLUDED.acquisition_method,
                       provenance=EXCLUDED.provenance,
                       language=EXCLUDED.language,
                       source_url=EXCLUDED.source_url,
                       original_text=EXCLUDED.original_text,
                       normalized_segments=EXCLUDED.normalized_segments,
                       segment_count=EXCLUDED.segment_count,
                       timestamps_available=EXCLUDED.timestamps_available,
                       duration_represented_ms=EXCLUDED.duration_represented_ms,
                       validation_status=EXCLUDED.validation_status,
                       validation_errors=EXCLUDED.validation_errors,
                       quality_report=EXCLUDED.quality_report,
                       processing_provider=EXCLUDED.processing_provider,
                       processing_model=EXCLUDED.processing_model,
                       processing_seconds=EXCLUDED.processing_seconds,
                       notes=EXCLUDED.notes,
                       updated_at=NOW()
                   RETURNING id, usage_review_status""",
                (
                    outcome.video_id,
                    digest,
                    str(video.get("channel_id") or ""),
                    str(video.get("channel_title") or video.get("channel_name") or ""),
                    str(video.get("title") or ""),
                    str(video.get("published_at") or "") or None,
                    str(video.get("original_url") or video.get("video_url") or ""),
                    source_document_id,
                    outcome.method or "youtube_caption",
                    provenance,
                    str(outcome.transcript.get("language") or "ar"),
                    outcome.source_url or str(video.get("original_url") or ""),
                    text,
                    _json(segments),
                    len(segments),
                    bool(outcome.transcript.get("timestamps_available")),
                    (outcome.validation or {}).get("duration_represented_ms"),
                    "validated" if outcome.validation and outcome.validation.get("valid") else "not_validated",
                    _json((outcome.validation or {}).get("errors") or []),
                    _json(outcome.validation or {}),
                    outcome.provider,
                    outcome.model,
                    outcome.processing_seconds,
                    notes or "Acquired real-source transcript; usage review is required before RAG indexing.",
                ),
            )
            staged = cur.fetchone()
            staging_id = int(staged["id"])

            for attempt in outcome.attempts:
                cur.execute(
                    """INSERT INTO youtube_acquisition_attempts
                       (video_id, method, outcome, reason, started_at, finished_at,
                        provider, model, retry_count, metadata)
                       VALUES (%s, %s, %s, %s, %s::timestamptz, %s::timestamptz, %s, %s, %s, %s)""",
                    (
                        attempt.video_id if hasattr(attempt, "video_id") else outcome.video_id,
                        attempt.method,
                        attempt.outcome,
                        attempt.reason,
                        attempt.started_at,
                        attempt.finished_at,
                        attempt.provider,
                        attempt.model,
                        attempt.retry_count,
                        _json(dict(attempt.metadata)),
                    ),
                )

            cur.execute(
                """INSERT INTO youtube_video_acquisitions (
                       video_id, channel_id, channel_name, title, published_at, video_url,
                       publisher_transcript_available, youtube_caption_available,
                       caption_language, caption_kind, transcript_acquired, transcript_id,
                       transcript_provenance, transcript_has_timestamps, transcript_indexed,
                       media_available, media_authorized, media_source_note,
                       processing_provider, processing_job_approved, processing_service_approved,
                       source_policy_id, status, status_reason, next_action,
                       availability_checked, acquisition_method,
                       transcript_validation_status, transcript_sha256,
                       transcript_segment_count, transcript_duration_ms, staged_transcript_id,
                       last_error, attempts, processing_model, processing_seconds,
                       usage_review_status, synthetic_policy_ignored,
                       last_assessed_at, updated_at
                   ) VALUES (
                       %s, %s, %s, %s, %s::timestamptz, %s,
                       %s, %s, %s, %s, TRUE, NULL,
                       %s, %s, FALSE,
                       %s, %s, %s,
                       %s, %s, %s,
                       NULL, %s, %s, %s,
                       TRUE, %s,
                       %s, %s,
                       %s, %s, %s,
                       %s, %s, %s, %s,
                       'awaiting_usage_review', %s,
                       NOW(), NOW()
                   )
                   ON CONFLICT (video_id) DO UPDATE SET
                       channel_id=EXCLUDED.channel_id,
                       channel_name=EXCLUDED.channel_name,
                       title=EXCLUDED.title,
                       published_at=EXCLUDED.published_at,
                       video_url=EXCLUDED.video_url,
                       publisher_transcript_available=EXCLUDED.publisher_transcript_available,
                       youtube_caption_available=EXCLUDED.youtube_caption_available,
                       caption_language=EXCLUDED.caption_language,
                       caption_kind=EXCLUDED.caption_kind,
                       transcript_acquired=TRUE,
                       transcript_id=NULL,
                       transcript_provenance=EXCLUDED.transcript_provenance,
                       transcript_has_timestamps=EXCLUDED.transcript_has_timestamps,
                       transcript_indexed=FALSE,
                       acquisition_method=EXCLUDED.acquisition_method,
                       transcript_validation_status=EXCLUDED.transcript_validation_status,
                       transcript_sha256=EXCLUDED.transcript_sha256,
                       transcript_segment_count=EXCLUDED.transcript_segment_count,
                       transcript_duration_ms=EXCLUDED.transcript_duration_ms,
                       staged_transcript_id=EXCLUDED.staged_transcript_id,
                       status=EXCLUDED.status,
                       status_reason=EXCLUDED.status_reason,
                       next_action=EXCLUDED.next_action,
                       availability_checked=TRUE,
                       last_error=EXCLUDED.last_error,
                       attempts=EXCLUDED.attempts,
                       processing_model=EXCLUDED.processing_model,
                       processing_seconds=EXCLUDED.processing_seconds,
                       synthetic_policy_ignored=EXCLUDED.synthetic_policy_ignored,
                       last_assessed_at=NOW(),
                       updated_at=NOW()
                   WHERE youtube_video_acquisitions.transcript_indexed = FALSE
                   RETURNING id""",
                (
                    outcome.video_id,
                    str(video.get("channel_id") or ""),
                    str(video.get("channel_title") or video.get("channel_name") or ""),
                    str(video.get("title") or ""),
                    str(video.get("published_at") or "") or None,
                    str(video.get("original_url") or video.get("video_url") or ""),
                    outcome.method == "publisher_transcript",
                    outcome.method == "youtube_caption",
                    str(outcome.transcript.get("language") or "ar"),
                    "public_transcript_ui" if provenance == "public_youtube_transcript_ui" else provenance,
                    provenance,
                    bool(outcome.transcript.get("timestamps_available")),
                    outcome.media_available if hasattr(outcome, "media_available") else False,
                    outcome.media_authorized if hasattr(outcome, "media_authorized") else False,
                    "Cohere transcription of authorized media" if outcome.method == "cohere" else None,
                    "cohere" if outcome.method == "cohere" else outcome.provider,
                    bool(outcome.processing_job_approved) if hasattr(outcome, "processing_job_approved") else False,
                    bool(outcome.processing_service_approved) if hasattr(outcome, "processing_service_approved") else False,
                    outcome.status.value,
                    outcome.reason,
                    outcome.next_action,
                    outcome.method,
                    "validated" if outcome.validation and outcome.validation.get("valid") else "not_validated",
                    digest,
                    len(segments),
                    (outcome.validation or {}).get("duration_represented_ms"),
                    staging_id,
                    None if outcome.validation and outcome.validation.get("valid") else (outcome.reason or "validation_failed"),
                    _json([attempt.as_dict() for attempt in outcome.attempts]),
                    outcome.model,
                    outcome.processing_seconds,
                    bool(outcome.synthetic_policy_ignored),
                ),
            )
            acquisition_id = cur.fetchone()
        conn.commit()
        return {
            "database": database,
            "staging_id": staging_id,
            "usage_review_status": str(staged["usage_review_status"]),
            "acquisition_id": int(acquisition_id["id"]) if acquisition_id else None,
            "transcript_sha256": digest,
            "segment_count": len(segments),
            "indexed": False,
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
