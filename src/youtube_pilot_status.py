"""Read-only status for the real Al-Warraq / eXtra News transcript pilot.

This module reports what is actually true in the local files and the connected
database. It never creates a grant, never treats the synthetic demo policy as
authorization, and never indexes anything.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import psycopg2
from psycopg2.extras import RealDictCursor

from src.authorized_transcript_pipeline import METADATA_CACHE, get_cached_video
from src.transcript_validation import report_markdown, validate_transcript_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PILOT_VIDEO_ID = "7lCnSmQBrD4"
PILOT_CHANNEL_ID = "UCGyS7uRX_tmdfAgf-4tsUlg"
PILOT_CHANNEL_NAME = "eXtra news"
PILOT_TRANSCRIPT = PROJECT_ROOT / "data" / "youtube_transcripts" / f"{PILOT_VIDEO_ID}.txt"
PILOT_PROVENANCE = "public_youtube_transcript_ui"
RAG_REQUIRED_OPERATIONS = frozenset({"retain", "embed", "retrieve", "display", "aggregate"})
SYNTHETIC_POLICY_PREFIX = "DEMO-SYNTHETIC"

UNCERTAIN_TERMS = (
    "مستشفى بلاق العام",
    "مستشفى بابا المركزي",
    "وال المتواجدين",
)


def _rows(conn, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute(sql, params)
        return [dict(row) for row in cur.fetchall()]


def _table_exists(conn, name: str) -> bool:
    rows = _rows(conn, "SELECT to_regclass(%s) AS present", (f"public.{name}",))
    return bool(rows and rows[0].get("present"))


def _valid_permission(row: Mapping[str, Any], now: datetime) -> bool:
    if str(row.get("authorization_status") or "") != "authorized" or row.get("revoked_at") is not None:
        return False
    if not row.get("reviewed_by") or not row.get("reviewed_at"):
        return False
    if row.get("expires_at") is not None and row["expires_at"] <= now:
        return False
    if row.get("retention_until") is not None and row["retention_until"] <= now:
        return False
    operations = set(row.get("allowed_operations") or [])
    if not RAG_REQUIRED_OPERATIONS.issubset(operations):
        return False
    required = ("grant_reference", "granted_by", "authorization_basis", "license_reference",
                "authorization_evidence_url", "retention_policy")
    return all(row.get(field) for field in required)


def _valid_policy(row: Mapping[str, Any], now: datetime) -> bool:
    reference = str(row.get("policy_reference") or "")
    if reference.upper().startswith(SYNTHETIC_POLICY_PREFIX):
        return False
    if str(row.get("status") or "") != "active":
        return False
    if not row.get("reviewer") or not row.get("reviewed_at"):
        return False
    if not str(row.get("evidence_url") or "").startswith("https://"):
        return False
    if row.get("expires_at") is not None and row["expires_at"] <= now:
        return False
    if row.get("retention_until") is not None and row["retention_until"] <= now:
        return False
    operations = set(row.get("allowed_operations") or [])
    if not RAG_REQUIRED_OPERATIONS.issubset(operations):
        return False
    scope = str(row.get("policy_scope") or "")
    if scope == "video" and str(row.get("video_id") or "") != PILOT_VIDEO_ID:
        return False
    if scope == "channel":
        if row.get("channel_id"):
            return str(row["channel_id"]) == PILOT_CHANNEL_ID
        return str(row.get("channel_name") or "").strip().casefold() == PILOT_CHANNEL_NAME.casefold()
    if scope == "publisher":
        name = str(row.get("publisher_name") or row.get("channel_name") or "").strip().casefold()
        return name == PILOT_CHANNEL_NAME.casefold()
    return False


def _db_snapshot(conn, now: datetime) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "source_document": None,
        "permissions": [],
        "valid_permission": None,
        "transcripts": [],
        "segments_count": 0,
        "transcript_chunks": 0,
        "policies": [],
        "valid_policy": None,
        "synthetic_policies": [],
        "staging": [],
        "acquisition": None,
    }
    if not _table_exists(conn, "source_documents"):
        return snapshot
    docs = _rows(
        conn,
        """SELECT id, source_type, source_item_id, title, original_url, processing_status
           FROM source_documents WHERE source_type='youtube' AND source_item_id=%s""",
        (PILOT_VIDEO_ID,),
    )
    if not docs:
        docs = _rows(
            conn,
            """SELECT id, source_type, source_item_id, title, original_url, processing_status
               FROM source_documents WHERE id=3233 AND source_type='youtube'""",
        )
    if docs:
        snapshot["source_document"] = docs[0]
        document_id = docs[0]["id"]
        if _table_exists(conn, "document_permissions"):
            snapshot["permissions"] = _rows(
                conn, "SELECT * FROM document_permissions WHERE source_document_id=%s ORDER BY id", (document_id,)
            )
            snapshot["valid_permission"] = next(
                (row for row in snapshot["permissions"] if _valid_permission(row, now)), None
            )
        if _table_exists(conn, "document_transcripts"):
            snapshot["transcripts"] = _rows(
                conn,
                """SELECT id, provenance, language, timestamps_available, is_active, created_at
                   FROM document_transcripts WHERE source_document_id=%s ORDER BY id""",
                (document_id,),
            )
            transcript_ids = [row["id"] for row in snapshot["transcripts"]]
            if transcript_ids and _table_exists(conn, "document_transcript_segments"):
                rows = _rows(
                    conn,
                    "SELECT COUNT(*) AS n FROM document_transcript_segments WHERE transcript_id = ANY(%s)",
                    (transcript_ids,),
                )
                snapshot["segments_count"] = int(rows[0]["n"]) if rows else 0
        if _table_exists(conn, "article_chunks"):
            rows = _rows(
                conn,
                """SELECT COUNT(*) AS n FROM article_chunks ac
                   JOIN analyzed_articles aa ON aa.id=ac.article_id
                   WHERE aa.source_document_id=%s AND ac.chunk_type='transcript_evidence' AND ac.is_active""",
                (document_id,),
            )
            snapshot["transcript_chunks"] = int(rows[0]["n"]) if rows else 0

    if _table_exists(conn, "youtube_source_policies"):
        policies = _rows(conn, "SELECT * FROM youtube_source_policies ORDER BY id")
        snapshot["policies"] = policies
        snapshot["synthetic_policies"] = [
            row for row in policies
            if str(row.get("policy_reference") or "").upper().startswith(SYNTHETIC_POLICY_PREFIX)
        ]
        snapshot["valid_policy"] = next((row for row in policies if _valid_policy(row, now)), None)

    if _table_exists(conn, "youtube_transcript_staging"):
        snapshot["staging"] = _rows(
            conn,
            """SELECT id, video_id, acquisition_method, provenance, validation_status,
                      usage_review_status, segment_count, timestamps_available,
                      duration_represented_ms, acquired_at
               FROM youtube_transcript_staging WHERE video_id=%s ORDER BY acquired_at DESC""",
            (PILOT_VIDEO_ID,),
        )
    if _table_exists(conn, "youtube_video_acquisitions"):
        rows = _rows(
            conn,
            """SELECT video_id, status, status_reason, transcript_acquired, transcript_indexed,
                      acquisition_method, transcript_validation_status, usage_review_status,
                      staged_transcript_id, transcript_segment_count, transcript_duration_ms
               FROM youtube_video_acquisitions WHERE video_id=%s""",
            (PILOT_VIDEO_ID,),
        )
        snapshot["acquisition"] = rows[0] if rows else None
    return snapshot


def build_pilot_status(conn=None, *, now: datetime | None = None) -> dict[str, Any]:
    """Return the real pilot state, including exact blockers."""
    current = now or datetime.now(timezone.utc)
    report = validate_transcript_file(
        PILOT_TRANSCRIPT,
        video_id=PILOT_VIDEO_ID,
        provenance=PILOT_PROVENANCE,
        language="ar",
        uncertain_terms=UNCERTAIN_TERMS,
    )
    try:
        video = get_cached_video(PILOT_VIDEO_ID, cache_dir=METADATA_CACHE)
        metadata_error = None
    except ValueError as exc:
        video = {
            "video_id": PILOT_VIDEO_ID,
            "title": "الهلال الأحمر المصري يواصل استجابته لحادث حريق الوراق ويمد خدمات الدعم الإنساني والنفسي",
            "channel_title": PILOT_CHANNEL_NAME,
            "channel_id": PILOT_CHANNEL_ID,
            "original_url": f"https://www.youtube.com/watch?v={PILOT_VIDEO_ID}",
            "published_at": "2026-11-29T13:22:14Z",
        }
        metadata_error = str(exc)

    snapshot: dict[str, Any] = {}
    db_error = None
    if conn is not None:
        try:
            snapshot = _db_snapshot(conn, current)
        except Exception as exc:  # read-only status must not break the dashboard
            db_error = f"{type(exc).__name__}: {exc}"
            snapshot = {}

    authorization = snapshot.get("valid_policy") or snapshot.get("valid_permission")
    authorization_kind = "source_policy" if snapshot.get("valid_policy") else (
        "document_permission" if snapshot.get("valid_permission") else None
    )
    indexed = bool(
        authorization
        and snapshot.get("transcript_chunks", 0) > 0
        and any(row.get("is_active") for row in snapshot.get("transcripts", []))
    )
    acquired = PILOT_TRANSCRIPT.is_file() and report.segment_count > 0
    validated = report.valid
    awaiting_review = acquired and authorization is None
    ready_for_rag = bool(authorization and not indexed)

    if indexed:
        status = "indexed"
    elif ready_for_rag:
        status = "ready_for_rag"
    elif awaiting_review:
        status = "awaiting_usage_review"
    elif acquired:
        status = "transcript_acquired"
    else:
        status = "not_acquired"

    blockers: list[str] = []
    blockers_ar: list[str] = []
    if not authorization:
        blockers.extend([
            "no genuinely reviewed, active eXtra News source policy or document permission applies",
            "authorization_status must be 'authorized' with revoked_at NULL",
            "grant_reference, granted_by, authorization_basis, license_reference, retention_policy are required",
            "reviewed_by and reviewed_at must identify a real reviewer",
            "authorization_evidence_url must be an HTTPS evidence URL",
            "allowed_operations must include retain, embed, retrieve, display, aggregate",
            "expiry and retention dates must be in the future",
        ])
        blockers_ar.extend([
            "لا توجد سياسة حقوق نشطة ومراجعة فعليًا لقناة eXtra News، ولا إذن مستندي ساري.",
            "يجب أن تكون حالة الإذن «مُصرحًا به» دون سجل إلغاء.",
            "يلزم استكمال مرجع الإذن والجهة المانحة وأساس التصريح ومرجع الترخيص وسياسة الاحتفاظ.",
            "يلزم تحديد مراجع فعلي وتاريخ مراجعة موثق.",
            "يلزم رابط دليل HTTPS يوثق الإذن.",
            "يجب أن يشمل الإذن عمليات الاحتفاظ والتضمين والاسترجاع والعرض والتجميع.",
            "يجب أن يكون تاريخا الانتهاء والاحتفاظ في المستقبل.",
        ])
    if authorization and not indexed:
        blockers.append("authorized transcript is not ingested or indexed in production RAG")
        blockers_ar.append("النص المصرح به لم يُدخل أو يُفهرس في بيئة الإنتاج.")

    stages = [
        {"key": "transcript_acquired", "label_ar": "النص مُحصّل", "state": "done" if acquired else "missing",
         "detail": f"{report.segment_count} مقطعًا من {PILOT_TRANSCRIPT.name}"},
        {"key": "transcript_validated", "label_ar": "النص مُتحقق منه", "state": "done" if validated else "blocked",
         "detail": "، ".join(report.errors) or "UTF-8 عربي، ترتيب محفوظ، لا نهايات مُختلقة"},
        {"key": "awaiting_usage_review", "label_ar": "بانتظار مراجعة الاستخدام",
         "state": "current" if awaiting_review else ("done" if authorization else "missing"),
         "detail": "لا توجد سياسة حقوق حقيقية لهذه القناة" if awaiting_review else ""},
        {"key": "ready_for_rag", "label_ar": "جاهز للاسترجاع",
         "state": "done" if ready_for_rag else ("current" if authorization and not indexed else "blocked"),
         "detail": "" if ready_for_rag else "يتطلب إذن استخدام مكتمل"},
        {"key": "indexed", "label_ar": "مفهرس في الإنتاج",
         "state": "done" if indexed else "blocked",
         "detail": "" if indexed else "لم يُفهرس؛ الإنتاج لم يُعدّل"},
    ]

    return {
        "video": {
            "video_id": PILOT_VIDEO_ID,
            "title": video.get("title"),
            "channel_name": video.get("channel_title"),
            "channel_id": video.get("channel_id"),
            "published_at": video.get("published_at"),
            "url": video.get("original_url") or f"https://www.youtube.com/watch?v={PILOT_VIDEO_ID}",
        },
        "status": status,
        "status_label_ar": {
            "awaiting_usage_review": "بانتظار مراجعة الاستخدام",
            "ready_for_rag": "جاهز للاسترجاع",
            "indexed": "مفهرس",
            "transcript_acquired": "النص مُحصّل",
            "not_acquired": "لم يُحصّل",
        }[status],
        "transcript_acquired": acquired,
        "transcript_validated": validated,
        "usage_authorized": authorization is not None,
        "authorization_kind": authorization_kind,
        "ready_for_rag": ready_for_rag,
        "indexed": indexed,
        "stages": stages,
        "blockers": blockers,
        "blockers_ar": blockers_ar,
        "quality_report": report.as_dict(),
        "quality_markdown": report_markdown(report.as_dict()),
        "provenance": PILOT_PROVENANCE,
        "acquisition_method": "youtube_caption",
        "uncertain_terms_preserved": list(report.uncertain_terms),
        "db_snapshot": snapshot,
        "db_error": db_error,
        "metadata_error": metadata_error,
        "synthetic_policy_ignored": bool(snapshot.get("synthetic_policies")),
        "notice_ar": (
            "التحقق التقني من النص لا يمنح حق الاستخدام. "
            "لا يُفهرس النص في RAG الإنتاج قبل وجود سياسة حقوق حقيقية مُراجعة تغطي كل العمليات."
        ),
    }
