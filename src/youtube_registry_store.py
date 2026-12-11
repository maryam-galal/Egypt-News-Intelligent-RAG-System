"""Read-only database projections for the YouTube registry dashboard.

The API uses these helpers so channel ranking and acquisition state stay
separate from the newspaper RAG read path. No function here writes, authorizes,
or fetches remote data. Missing Phase 2 tables are treated as an empty registry
so an older database remains usable.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from src.youtube_acquisition_workflow import (
    STATUS_LABELS_AR,
    AcquisitionDecision,
    SourcePolicy,
    VideoObservation,
    WorkflowStatus,
    acquisition_summary as summarize_decisions,
    decide_acquisition,
)
from src.youtube_channel_scoring import (
    CRITERION_LABELS,
    CRITERION_WEIGHTS,
    ChannelProfile,
    CriterionEvidence,
    analyze_gaps,
    classify_channel,
    score_channel,
)
from src.youtube_transcript_acquisition import load_cached_videos

REGISTRY_TABLE = "youtube_channel_registry"
EVIDENCE_TABLE = "youtube_channel_score_evidence"
POLICY_TABLE = "youtube_source_policies"
ACQUISITION_TABLE = "youtube_video_acquisitions"
PUBLIC_TRANSCRIPT_PROVENANCE = frozenset({
    "publisher_public_transcript", "youtube_manual_caption",
    "youtube_auto_caption", "youtube_public_transcript_ui",
    "asr_from_public_audio",
})


def _public_transcript_override(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Public transcripts need no permission policy; show them as indexed.

    The workflow decision engine is permission-oriented. Public acquisition
    rows are already persisted and indexed, so recomputing them as
    ``awaiting_usage_review`` would misreport a ready source.
    """
    provenance = str(row.get("transcript_provenance") or "")
    if provenance not in PUBLIC_TRANSCRIPT_PROVENANCE:
        return None
    if not row.get("transcript_acquired") or not row.get("transcript_indexed"):
        return None
    timestamps = bool(row.get("transcript_has_timestamps"))
    return {
        "status": WorkflowStatus.INDEXED.value,
        "status_label_ar": STATUS_LABELS_AR[WorkflowStatus.INDEXED.value],
        "status_reason": str(row.get("status_reason") or "public_transcript_indexed"),
        "next_action": "none",
        "availability_checked": True,
        "policy_reference": None,
        "policy_active": False,
        "ready_for_rag": False,
        "indexed": True,
        "acquisition_method": (
            str(row.get("acquisition_method") or "")
            or str(row.get("provider") or "")
            or provenance
        ),
        "transcript_available": True,
        "timestamp_mode": "segment_timestamps" if timestamps else "video_link_only",
        "cohere": {
            "ready": False,
            "blocked_reasons": [],
            "service_called": str(row.get("provider") or "") == "cohere",
            "timestamps_supported": timestamps,
            "note": "Public transcript indexed directly; no permission review required.",
        },
    }



def _table_exists(conn, name: str) -> bool:
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass(%s) IS NOT NULL AS present", (f"public.{name}",))
            row = cur.fetchone()
    except Exception:
        return False
    if not row:
        return False
    if isinstance(row, Mapping):
        return bool(row.get("present"))
    return bool(row[0])


def _rows(conn, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(sql, tuple(params))
        return [dict(row) for row in cur.fetchall()]


def phase2_schema_ready(conn) -> bool:
    """True when migration 007 has been applied to this database."""
    if not _table_exists(conn, REGISTRY_TABLE):
        return False
    rows = _rows(
        conn,
        """SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = %s""",
        (REGISTRY_TABLE,),
    )
    columns = {str(row.get("column_name") or "") for row in rows}
    return {
        "verification_tier", "classification", "source_type",
        "score_breakdown", "verified_ranking_position",
    }.issubset(columns)


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        import json
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _breakdown(row: Mapping[str, Any]) -> dict[str, Any]:
    value = _json_value(row.get("score_breakdown"))
    if isinstance(value, dict):
        return value
    return {}


def _criteria_from_row(row: Mapping[str, Any]) -> dict[str, CriterionEvidence]:
    criteria = _breakdown(row).get("criteria")
    if not isinstance(criteria, dict):
        return {}
    result: dict[str, CriterionEvidence] = {}
    for key, value in criteria.items():
        if not isinstance(value, dict):
            continue
        try:
            result[str(key)] = CriterionEvidence(
                score=float(value.get("score", 0)),
                rationale=str(value.get("rationale") or "no rationale recorded"),
                evidence_urls=tuple(value.get("evidence_urls") or ()),
                confidence=str(value.get("confidence") or "low"),
            )
        except (TypeError, ValueError):
            continue
    return result


def profile_from_row(row: Mapping[str, Any]) -> ChannelProfile:
    """Reconstruct the scoring profile stored in one registry row."""
    return ChannelProfile(
        candidate_key=str(row.get("candidate_key") or ""),
        channel_name=str(row.get("channel_name") or ""),
        official_channel_url=str(row.get("official_channel_url") or ""),
        channel_id=str(row.get("channel_id") or ""),
        parent_media_organization=str(row.get("parent_media_organization") or ""),
        content_owner=str(row.get("content_owner") or ""),
        ownership_evidence_status=str(row.get("ownership_evidence_status") or "unknown"),
        organization_country=str(row.get("organization_country") or ""),
        language=str(row.get("language") or ""),
        news_category=str(row.get("news_category") or ""),
        geographic_coverage=str(row.get("geographic_coverage") or ""),
        editorial_topics=tuple(row.get("editorial_topics") or ()),
        verification_status=str(row.get("verification_status") or "candidate"),
        verification_tier=str(row.get("verification_tier") or "research_only"),
        identity_evidence_url=str(row.get("identity_evidence_url") or ""),
        identity_evidence_note=str(row.get("identity_evidence_note") or ""),
        research_provisional_score=(
            float(row["research_provisional_score"])
            if row.get("research_provisional_score") is not None else None
        ),
        source_type=str(row.get("source_type") or "unknown"),
        scores=_criteria_from_row(row),
    )


def list_channels(
    conn,
    *,
    verified_only: bool = False,
    classification: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    if not phase2_schema_ready(conn):
        return {
            "channels": [],
            "total": 0,
            "notice": "Phase 2 channel registry is not installed; apply migration 007.",
        }
    where = ["verification_status <> 'excluded'"]
    params: list[Any] = []
    if verified_only:
        where.append("verification_status = 'identity_verified'")
    if classification:
        where.append("classification = %s")
        params.append(classification)
    where_sql = " AND ".join(where)
    rows = _rows(
        conn,
        f"""SELECT * FROM {REGISTRY_TABLE}
            WHERE {where_sql}
            ORDER BY ranking_score DESC NULLS LAST, channel_name
            LIMIT %s OFFSET %s""",
        [*params, limit, offset],
    )
    total_row = _rows(conn, f"SELECT COUNT(*) AS total FROM {REGISTRY_TABLE} WHERE {where_sql}", params)
    total = int(total_row[0]["total"]) if total_row else len(rows)
    channels = []
    for row in rows:
        profile = profile_from_row(row)
        scored = score_channel(profile)
        item = {
            "candidate_key": row.get("candidate_key"),
            "channel_name": row.get("channel_name"),
            "official_channel_url": row.get("official_channel_url"),
            "channel_id": row.get("channel_id"),
            "parent_media_organization": row.get("parent_media_organization"),
            "content_owner": row.get("content_owner"),
            "ownership_evidence_status": row.get("ownership_evidence_status"),
            "organization_country": row.get("organization_country"),
            "language": row.get("language"),
            "news_category": row.get("news_category"),
            "geographic_coverage": row.get("geographic_coverage"),
            "editorial_topics": list(row.get("editorial_topics") or []),
            "verification_status": row.get("verification_status"),
            "verification_tier": row.get("verification_tier") or profile.verification_tier,
            "classification": row.get("classification") or classify_channel(profile),
            "source_type": row.get("source_type"),
            "identity_evidence_url": row.get("identity_evidence_url"),
            "identity_evidence_note": row.get("identity_evidence_note"),
            "ranking_score": float(row["ranking_score"]) if row.get("ranking_score") is not None else scored.weighted_score,
            "verified_ranking_position": row.get("verified_ranking_position"),
            "ranking_position": row.get("ranking_position"),
            "score_confidence": row.get("score_confidence") or scored.confidence,
            "score_breakdown": _breakdown(row),
            "research_provisional_score": (
                float(row["research_provisional_score"])
                if row.get("research_provisional_score") is not None else None
            ),
            "last_scored_at": row.get("last_scored_at"),
            "verified": bool(row.get("verification_status") == "identity_verified"),
        }
        channels.append(item)
    return {"channels": channels, "total": total, "verified_only": verified_only, "classification": classification}


def get_channel(conn, candidate_key: str) -> dict[str, Any] | None:
    if not phase2_schema_ready(conn):
        return None
    rows = _rows(conn, f"SELECT * FROM {REGISTRY_TABLE} WHERE candidate_key = %s", (candidate_key,))
    if not rows:
        return None
    row = rows[0]
    profile = profile_from_row(row)
    scored = score_channel(profile)
    return {
        "channel": {
            "candidate_key": row.get("candidate_key"),
            "channel_name": row.get("channel_name"),
            "official_channel_url": row.get("official_channel_url"),
            "channel_id": row.get("channel_id"),
            "parent_media_organization": row.get("parent_media_organization"),
            "content_owner": row.get("content_owner"),
            "ownership_evidence_status": row.get("ownership_evidence_status"),
            "organization_country": row.get("organization_country"),
            "language": row.get("language"),
            "news_category": row.get("news_category"),
            "geographic_coverage": row.get("geographic_coverage"),
            "editorial_topics": list(row.get("editorial_topics") or []),
            "verification_status": row.get("verification_status"),
            "verification_tier": row.get("verification_tier"),
            "classification": row.get("classification") or classify_channel(profile),
            "identity_evidence_url": row.get("identity_evidence_url"),
            "identity_evidence_note": row.get("identity_evidence_note"),
            "ranking_score": (
                float(row["ranking_score"]) if row.get("ranking_score") is not None else scored.weighted_score
            ),
            "verified_ranking_position": row.get("verified_ranking_position"),
            "score_confidence": row.get("score_confidence") or scored.confidence,
            "score_breakdown": _breakdown(row),
            "research_provisional_score": (
                float(row["research_provisional_score"])
                if row.get("research_provisional_score") is not None else None
            ),
        },
        "criterion_labels": CRITERION_LABELS,
        "criterion_weights": CRITERION_WEIGHTS,
    }


def channel_summary(conn) -> dict[str, Any]:
    if not phase2_schema_ready(conn):
        return {
            "total": 0,
            "verified": 0,
            "provisional": 0,
            "notice": "Phase 2 channel registry is not installed; apply migration 007.",
        }
    rows = _rows(
        conn,
        f"""SELECT
              COUNT(*) FILTER (WHERE verification_status <> 'excluded') AS total,
              COUNT(*) FILTER (WHERE verification_status = 'identity_verified') AS verified,
              COUNT(*) FILTER (WHERE verification_status <> 'excluded'
                                 AND verification_tier = 'channel_id_verified') AS exact_id,
              COUNT(*) FILTER (WHERE verification_status <> 'excluded'
                                 AND verification_tier = 'publisher_linked_url') AS publisher_linked,
              COUNT(*) FILTER (WHERE verification_status <> 'excluded'
                                 AND verification_tier = 'research_verified') AS research_verified,
              COUNT(*) FILTER (WHERE verification_status <> 'excluded'
                                 AND verification_tier IN ('research_only', 'conflict')) AS unverified,
              COUNT(*) FILTER (WHERE verification_status = 'excluded') AS excluded,
              COUNT(*) FILTER (WHERE verification_status <> 'excluded'
                                 AND classification = 'egyptian') AS egyptian,
              COUNT(*) FILTER (WHERE verification_status <> 'excluded'
                                 AND classification = 'regional_arabic') AS regional_arabic,
              COUNT(*) FILTER (WHERE verification_status <> 'excluded'
                                 AND classification = 'international_arabic') AS international_arabic
            FROM {REGISTRY_TABLE}""",
    )
    result = dict(rows[0]) if rows else {}
    for key in ("total", "verified", "exact_id", "publisher_linked", "research_verified", "unverified", "excluded",
                "egyptian", "regional_arabic", "international_arabic"):
        result[key] = int(result.get(key) or 0)
    result["provisional"] = result["total"] - result["verified"]
    return result


def _policy_from_row(row: Mapping[str, Any]) -> SourcePolicy | None:
    try:
        return SourcePolicy(
            policy_reference=str(row.get("policy_reference") or ""),
            channel_name=str(row.get("channel_name") or ""),
            channel_id=str(row.get("channel_id") or ""),
            publisher_name=str(row.get("publisher_name") or ""),
            video_id=str(row.get("video_id") or ""),
            policy_scope=str(row.get("policy_scope") or "channel"),
            authorization_basis=str(row.get("authorization_basis") or "other_documented"),
            allowed_operations=tuple(row.get("allowed_operations") or ()),
            retention_policy=str(row.get("retention_policy") or "indefinite"),
            retention_until=row.get("retention_until"),
            reviewer=str(row.get("reviewer") or ""),
            reviewed_at=row.get("reviewed_at"),
            evidence_url=str(row.get("evidence_url") or ""),
            status=str(row.get("status") or "draft"),
            expires_at=row.get("expires_at"),
            notes=str(row.get("notes") or ""),
        )
    except (TypeError, ValueError):
        return None


def list_policies(conn, *, active_only: bool = False) -> list[dict[str, Any]]:
    if not _table_exists(conn, POLICY_TABLE):
        return []
    where = "WHERE status = 'active'" if active_only else ""
    rows = _rows(conn, f"SELECT * FROM {POLICY_TABLE} {where} ORDER BY reviewed_at DESC NULLS LAST")
    result = []
    for row in rows:
        policy = _policy_from_row(row)
        item = policy.as_dict() if policy else {
            key: (value.isoformat() if isinstance(value, datetime) else value)
            for key, value in row.items()
        }
        item["is_active"] = bool(policy and policy.is_active())
        result.append(item)
    return result


def _observation_from_row(row: Mapping[str, Any], policy: SourcePolicy | None = None) -> VideoObservation:
    return VideoObservation(
        video_id=str(row.get("video_id") or ""),
        title=str(row.get("title") or ""),
        channel_name=str(row.get("channel_name") or ""),
        channel_id=str(row.get("channel_id") or ""),
        publisher_name=str(row.get("publisher_name") or ""),
        published_at=str(row.get("published_at") or ""),
        video_url=str(row.get("video_url") or ""),
        publisher_transcript_available=row.get("publisher_transcript_available"),
        youtube_caption_available=row.get("youtube_caption_available"),
        caption_language=str(row.get("caption_language") or ""),
        caption_kind=str(row.get("caption_kind") or ""),
        transcript_acquired=bool(row.get("transcript_acquired")),
        transcript_provenance=str(row.get("transcript_provenance") or ""),
        transcript_has_timestamps=row.get("transcript_has_timestamps"),
        transcript_indexed=bool(row.get("transcript_indexed")),
        media_available=bool(row.get("media_available")),
        media_authorized=bool(row.get("media_authorized")),
        media_source_note=str(row.get("media_source_note") or ""),
        processing_provider=str(row.get("processing_provider") or "cohere"),
        processing_job_approved=bool(row.get("processing_job_approved")),
        processing_service_approved=bool(row.get("processing_service_approved")),
        usage_denied=bool(row.get("status") == WorkflowStatus.REJECTED.value),
        policy=policy,
        notes=str(row.get("notes") or ""),
    )


def _acquisition_method(row: Mapping[str, Any]) -> str | None:
    if row.get("publisher_transcript_available"):
        return "publisher_transcript"
    if row.get("youtube_caption_available"):
        return "youtube_caption"
    if row.get("transcript_acquired"):
        return str(row.get("transcript_provenance") or "acquired_transcript")
    if row.get("processing_provider"):
        return str(row.get("processing_provider"))
    return None


def _cached_row(video: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "video_id": str(video.get("video_id") or ""),
        "title": str(video.get("title") or ""),
        "channel_name": str(video.get("channel_title") or ""),
        "channel_id": str(video.get("channel_id") or ""),
        "published_at": str(video.get("published_at") or ""),
        "video_url": str(video.get("original_url") or ""),
        "publisher_transcript_available": None,
        "youtube_caption_available": None,
        "caption_language": None,
        "caption_kind": None,
        "transcript_acquired": False,
        "transcript_id": None,
        "transcript_provenance": None,
        "transcript_has_timestamps": None,
        "transcript_indexed": False,
        "media_available": False,
        "media_authorized": False,
        "media_source_note": None,
        "processing_provider": None,
        "processing_job_approved": False,
        "processing_service_approved": False,
        "source_policy_id": None,
        "status": WorkflowStatus.METADATA_ONLY.value,
        "status_reason": "transcript_availability_not_checked",
        "next_action": "check_publisher_and_youtube_captions",
        "availability_checked": False,
        "last_assessed_at": None,
        "policy_reference": None,
    }


def _merge_acquisition_rows(
    cached: Sequence[Mapping[str, Any]],
    stored: Sequence[Mapping[str, Any]],
    policies: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    policy_by_id = {row.get("id"): row for row in policies}
    policy_by_ref = {row.get("policy_reference"): row for row in policies}
    stored_by_video = {str(row.get("video_id")): row for row in stored}
    merged: list[dict[str, Any]] = []
    for video in cached:
        video_id = str(video.get("video_id") or "")
        if not video_id:
            continue
        row = dict(stored_by_video.get(video_id) or _cached_row(video))
        row.setdefault("channel_name", video.get("channel_title") or "")
        row.setdefault("title", video.get("title") or "")
        row.setdefault("video_url", video.get("original_url") or "")
        if not row.get("channel_name"):
            row["channel_name"] = video.get("channel_title") or ""
        if not row.get("video_url"):
            row["video_url"] = video.get("original_url") or ""
        policy_row = policy_by_id.get(row.get("source_policy_id"))
        if policy_row is None and row.get("policy_reference"):
            policy_row = policy_by_ref.get(row.get("policy_reference"))
        policy = _policy_from_row(policy_row) if policy_row else None
        observation = _observation_from_row(row, policy)
        decision = decide_acquisition(observation)
        row.update(_public_transcript_override(row) or {
            "status": decision.status.value,
            "status_label_ar": STATUS_LABELS_AR[decision.status.value],
            "status_reason": row.get("status_reason") or decision.reason,
            "next_action": row.get("next_action") or decision.next_action,
            "availability_checked": decision.availability_checked,
            "policy_reference": decision.policy_reference,
            "policy_active": decision.policy_active,
            "ready_for_rag": decision.ready_for_rag,
            "indexed": decision.indexed,
            "acquisition_method": _acquisition_method(row),
            "transcript_available": decision.transcript_available,
            "timestamp_mode": decision.timestamp_mode,
            "cohere": decision.cohere.as_dict(),
        })
        merged.append(row)
    # Include stored videos that are not in the current metadata cache.
    cached_ids = {str(video.get("video_id")) for video in cached}
    for video_id, stored_row in stored_by_video.items():
        if video_id in cached_ids:
            continue
        row = dict(stored_row)
        policy_row = policy_by_id.get(row.get("source_policy_id"))
        policy = _policy_from_row(policy_row) if policy_row else None
        observation = _observation_from_row(row, policy)
        decision = decide_acquisition(observation)
        row.update(_public_transcript_override(row) or {
            "status": decision.status.value,
            "status_label_ar": STATUS_LABELS_AR[decision.status.value],
            "status_reason": row.get("status_reason") or decision.reason,
            "next_action": row.get("next_action") or decision.next_action,
            "availability_checked": decision.availability_checked,
            "policy_reference": decision.policy_reference,
            "policy_active": decision.policy_active,
            "ready_for_rag": decision.ready_for_rag,
            "indexed": decision.indexed,
            "acquisition_method": _acquisition_method(row),
            "transcript_available": decision.transcript_available,
            "timestamp_mode": decision.timestamp_mode,
            "cohere": decision.cohere.as_dict(),
        })
        merged.append(row)
    merged.sort(key=lambda item: (str(item.get("published_at") or ""), str(item.get("video_id") or "")), reverse=True)
    return merged


def list_discovery(
    conn,
    *,
    limit: int = 20,
    status: str | None = None,
    cache_dir=None,
) -> dict[str, Any]:
    cached = load_cached_videos(cache_dir) if cache_dir else load_cached_videos()
    stored: list[dict[str, Any]] = []
    policies: list[dict[str, Any]] = []
    if _table_exists(conn, ACQUISITION_TABLE):
        stored = _rows(conn, f"SELECT * FROM {ACQUISITION_TABLE} ORDER BY published_at DESC NULLS LAST, video_id")
    if _table_exists(conn, POLICY_TABLE):
        policies = _rows(conn, f"SELECT * FROM {POLICY_TABLE}")
    merged = _merge_acquisition_rows(cached, stored, policies)
    if status:
        merged = [item for item in merged if item.get("status") == status]
    total = len(merged)
    return {
        "videos": merged[:limit],
        "total": total,
        "cached_metadata_count": len(cached),
        "stored_acquisition_count": len(stored),
        "status_filter": status,
    }


def acquisition_summary(conn, *, cache_dir=None) -> dict[str, Any]:
    discovery = list_discovery(conn, limit=10_000, cache_dir=cache_dir)
    decisions = [
        AcquisitionDecision(
            video_id=str(item.get("video_id") or ""),
            status=WorkflowStatus(str(item.get("status") or "metadata_only")),
            reason=str(item.get("status_reason") or ""),
            next_action=str(item.get("next_action") or ""),
            required_actions=(),
            policy_reference=item.get("policy_reference"),
            policy_active=bool(item.get("policy_active")),
            availability_checked=bool(item.get("availability_checked")),
            transcript_available=bool(item.get("transcript_available")),
            timestamp_mode=str(item.get("timestamp_mode") or "unknown"),
            cohere=None,  # type: ignore[arg-type]
        )
        for item in discovery["videos"]
    ]
    summary = summarize_decisions(decisions)
    summary["cached_metadata_count"] = discovery["cached_metadata_count"]
    summary["stored_acquisition_count"] = discovery["stored_acquisition_count"]
    return summary


def get_acquisition(conn, video_id: str, *, cache_dir=None) -> dict[str, Any] | None:
    discovery = list_discovery(conn, limit=10_000, cache_dir=cache_dir)
    for item in discovery["videos"]:
        if str(item.get("video_id")) == video_id:
            policy = None
            if item.get("source_policy_id") and _table_exists(conn, POLICY_TABLE):
                rows = _rows(conn, f"SELECT * FROM {POLICY_TABLE} WHERE id = %s", (item["source_policy_id"],))
                policy = _policy_from_row(rows[0]) if rows else None
            observation = _observation_from_row(item, policy)
            decision = decide_acquisition(observation)
            return {"video": item, "decision": decision.as_dict(), "policy": policy.as_dict() if policy else None}
    return None


def gap_report(conn) -> dict[str, Any]:
    if not phase2_schema_ready(conn):
        return {"total_candidates": 0, "verified_candidates": 0, "gaps": []}
    rows = _rows(conn, f"SELECT * FROM {REGISTRY_TABLE} WHERE verification_status <> 'excluded'")
    scores = [score_channel(profile_from_row(row)) for row in rows]
    return analyze_gaps(scores)
