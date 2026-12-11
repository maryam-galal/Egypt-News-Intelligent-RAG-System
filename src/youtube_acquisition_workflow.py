"""Separate transcript acquisition from downstream usage permission.

This module implements the Phase 2 decision workflow. It never contacts YouTube,
never calls Cohere, and never downloads media. It only classifies explicitly
supplied observations and resolves documented, reviewed source-level policies.

Statuses are intentionally separate from transcript availability:

    metadata_only                 no availability observation yet
    transcript_available          a usable transcript was observed or acquired
    transcription_required        media is authorized and processing is approved
    awaiting_media_permission     no authorized media is available
    awaiting_processing_approval  media is authorized but the provider job is not
    awaiting_usage_review         a transcript exists but reuse rights are not active
    ready_for_rag                 transcript is indexed and the policy is active
    rejected                      rights were denied or a policy was revoked

A public transcript is an availability observation, not a reuse license.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from src.transcript_ingestion import normalize_transcript_text

REQUIRED_RAG_OPERATIONS = frozenset({"retain", "analyze", "embed", "retrieve", "display", "aggregate"})


class WorkflowStatus(str, Enum):
    METADATA_ONLY = "metadata_only"
    TRANSCRIPT_AVAILABLE = "transcript_available"
    TRANSCRIPTION_REQUIRED = "transcription_required"
    AWAITING_MEDIA_PERMISSION = "awaiting_media_permission"
    AWAITING_PROCESSING_APPROVAL = "awaiting_processing_approval"
    AWAITING_USAGE_REVIEW = "awaiting_usage_review"
    READY_FOR_RAG = "ready_for_rag"
    INDEXED = "indexed"
    REJECTED = "rejected"


STATUS_LABELS_AR: dict[str, str] = {
    WorkflowStatus.METADATA_ONLY.value: "بيانات وصفية فقط",
    WorkflowStatus.TRANSCRIPT_AVAILABLE.value: "النص متاح",
    WorkflowStatus.TRANSCRIPTION_REQUIRED.value: "يلزم تفريغ",
    WorkflowStatus.AWAITING_MEDIA_PERMISSION.value: "بانتظار إذن الوسائط",
    WorkflowStatus.AWAITING_PROCESSING_APPROVAL.value: "بانتظار اعتماد المعالجة",
    WorkflowStatus.AWAITING_USAGE_REVIEW.value: "بانتظار مراجعة الاستخدام",
    WorkflowStatus.READY_FOR_RAG.value: "جاهز للاسترجاع",
    WorkflowStatus.INDEXED.value: "مفهرس",
    WorkflowStatus.REJECTED.value: "مرفوض",
}


def _as_aware(value: datetime | str | None, field_name: str) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{field_name} must be an ISO-8601 timestamp") from exc
    if not isinstance(value, datetime):
        raise ValueError(f"{field_name} must be a datetime or ISO-8601 string")
    if value.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value


def _normalize_identifier(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold()
    text = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", text)
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"}))
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


@dataclass(frozen=True, slots=True)
class SourcePolicy:
    """A documented, reviewed rights policy that can cover multiple videos."""

    policy_reference: str
    channel_name: str
    policy_scope: str = "channel"
    channel_id: str = ""
    publisher_name: str = ""
    video_id: str = ""
    authorization_basis: str = "other_documented"
    allowed_operations: tuple[str, ...] = tuple(sorted(REQUIRED_RAG_OPERATIONS))
    retention_policy: str = "indefinite"
    retention_until: datetime | str | None = None
    reviewer: str = ""
    reviewed_at: datetime | str | None = None
    evidence_url: str = ""
    status: str = "active"
    expires_at: datetime | str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not (self.policy_reference or "").strip():
            raise ValueError("policy_reference is required")
        if not (self.channel_name or "").strip():
            raise ValueError("channel_name is required")
        if self.policy_scope not in {"channel", "publisher", "video"}:
            raise ValueError("policy_scope must be channel, publisher, or video")
        if self.authorization_basis not in {"creator_supplied", "licensed_provider", "other_documented"}:
            raise ValueError("unsupported authorization_basis")
        if self.status not in {"active", "expired", "revoked", "draft"}:
            raise ValueError("unsupported policy status")
        if self.retention_policy not in {"indefinite", "until"}:
            raise ValueError("retention_policy must be indefinite or until")
        if self.policy_scope == "channel" and not self.channel_id.strip():
            raise ValueError("channel-scoped policies require channel_id")
        if self.policy_scope == "video" and not self.video_id.strip():
            raise ValueError("video-scoped policies require video_id")
        if self.policy_scope == "publisher" and not (self.publisher_name or self.channel_name).strip():
            raise ValueError("publisher-scoped policies require a publisher name")
        if self.status == "active":
            if not self.reviewer.strip() or not self.reviewed_at:
                raise ValueError("active policies require a reviewer and reviewed_at")
            if not self.evidence_url.startswith("https://"):
                raise ValueError("active policies require an HTTPS evidence_url")
            if self.retention_policy == "until" and not self.retention_until:
                raise ValueError("retention_policy='until' requires retention_until")
        object.__setattr__(self, "allowed_operations", tuple(dict.fromkeys(str(op) for op in self.allowed_operations)))
        object.__setattr__(self, "retention_until", _as_aware(self.retention_until, "retention_until"))
        object.__setattr__(self, "reviewed_at", _as_aware(self.reviewed_at, "reviewed_at"))
        object.__setattr__(self, "expires_at", _as_aware(self.expires_at, "expires_at"))

    def allows(self, operations: Iterable[str]) -> bool:
        return set(operations).issubset(set(self.allowed_operations))

    def is_active(self, *, now: datetime | None = None) -> bool:
        current = now or datetime.now(timezone.utc)
        if self.status != "active" or not self.reviewer.strip() or not self.reviewed_at:
            return False
        if not self.evidence_url.startswith("https://"):
            return False
        if self.expires_at is not None and self.expires_at <= current:
            return False
        if self.retention_until is not None and self.retention_until <= current:
            return False
        return True

    def matches(self, video: "VideoObservation") -> bool:
        if self.policy_scope == "video":
            return bool(self.video_id) and self.video_id == video.video_id
        if self.policy_scope == "channel":
            if self.channel_id and video.channel_id:
                return self.channel_id == video.channel_id
            return _normalize_identifier(self.channel_name) == _normalize_identifier(video.channel_name)
        publisher = self.publisher_name or self.channel_name
        return _normalize_identifier(publisher) in {
            _normalize_identifier(video.channel_name),
            _normalize_identifier(video.publisher_name),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_reference": self.policy_reference,
            "channel_name": self.channel_name,
            "channel_id": self.channel_id,
            "publisher_name": self.publisher_name,
            "video_id": self.video_id,
            "policy_scope": self.policy_scope,
            "authorization_basis": self.authorization_basis,
            "allowed_operations": list(self.allowed_operations),
            "retention_policy": self.retention_policy,
            "retention_until": self.retention_until.isoformat() if self.retention_until else None,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at.isoformat() if self.reviewed_at else None,
            "evidence_url": self.evidence_url,
            "status": self.status,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "notes": self.notes,
        }


@dataclass(slots=True)
class VideoObservation:
    """Explicit observations for one video; no field is discovered automatically."""

    video_id: str
    title: str
    channel_name: str
    channel_id: str = ""
    publisher_name: str = ""
    published_at: str = ""
    video_url: str = ""
    publisher_transcript_available: bool | None = None
    youtube_caption_available: bool | None = None
    caption_language: str = ""
    caption_kind: str = ""
    transcript_acquired: bool = False
    transcript_provenance: str = ""
    transcript_has_timestamps: bool | None = None
    transcript_indexed: bool = False
    media_available: bool = False
    media_authorized: bool = False
    media_source_note: str = ""
    processing_provider: str = "cohere"
    processing_job_approved: bool = False
    processing_service_approved: bool = False
    usage_denied: bool = False
    policy: SourcePolicy | None = None
    notes: str = ""

    @property
    def availability_checked(self) -> bool:
        return self.publisher_transcript_available is not None or self.youtube_caption_available is not None

    @property
    def transcript_available(self) -> bool:
        return bool(self.publisher_transcript_available) or bool(self.youtube_caption_available)

    @property
    def access_route(self) -> str | None:
        if self.publisher_transcript_available:
            return "publisher_transcript"
        if self.youtube_caption_available:
            return "youtube_caption"
        return None


@dataclass(frozen=True, slots=True)
class CohereReadiness:
    ready: bool
    blocked_reasons: tuple[str, ...]
    service_called: bool = False
    timestamps_supported: bool = False
    note: str = "The adapter is opt-in and requires a separately approved job; this check performs no network call."

    def as_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "blocked_reasons": list(self.blocked_reasons),
            "service_called": self.service_called,
            "timestamps_supported": self.timestamps_supported,
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class AcquisitionDecision:
    video_id: str
    status: WorkflowStatus
    reason: str
    next_action: str
    required_actions: tuple[str, ...]
    policy_reference: str | None
    policy_active: bool
    availability_checked: bool
    transcript_available: bool
    timestamp_mode: str
    cohere: CohereReadiness

    @property
    def ready_for_rag(self) -> bool:
        return self.status is WorkflowStatus.READY_FOR_RAG

    @property
    def indexed(self) -> bool:
        return self.status is WorkflowStatus.INDEXED

    def as_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "status": self.status.value,
            "status_label_ar": STATUS_LABELS_AR[self.status.value],
            "reason": self.reason,
            "next_action": self.next_action,
            "required_actions": list(self.required_actions),
            "policy_reference": self.policy_reference,
            "policy_active": self.policy_active,
            "availability_checked": self.availability_checked,
            "transcript_available": self.transcript_available,
            "timestamp_mode": self.timestamp_mode,
            "cohere": self.cohere.as_dict(),
        }


def _policy_state(policy: SourcePolicy | None, video: VideoObservation, now: datetime) -> tuple[bool, str]:
    if policy is None:
        return False, "no_documented_source_policy"
    if policy.status == "revoked":
        return False, "source_policy_revoked"
    if policy.status == "expired":
        return False, "source_policy_expired"
    if policy.status == "draft":
        return False, "source_policy_not_reviewed"
    if not policy.matches(video):
        return False, "source_policy_does_not_match_channel"
    if not policy.is_active(now=now):
        if policy.expires_at is not None and policy.expires_at <= now:
            return False, "source_policy_expired"
        return False, "source_policy_inactive"
    if not policy.allows(REQUIRED_RAG_OPERATIONS):
        return False, "source_policy_operations_incomplete"
    return True, "active"


def _cohere_readiness(video: VideoObservation, policy_active: bool) -> CohereReadiness:
    blocked: list[str] = []
    if video.transcript_acquired:
        blocked.append("transcript_already_acquired")
    if not video.media_available:
        blocked.append("no_local_media")
    if not video.media_authorized:
        blocked.append("media_not_authorized")
    if not video.processing_job_approved:
        blocked.append("job_not_approved")
    if not video.processing_service_approved:
        blocked.append("service_not_approved")
    if not policy_active:
        blocked.append("usage_policy_not_active")
    if video.usage_denied:
        blocked.append("usage_denied")
    return CohereReadiness(
        ready=not blocked,
        blocked_reasons=tuple(blocked),
        service_called=False,
        timestamps_supported=False,
    )


def decide_acquisition(video: VideoObservation, *, now: datetime | None = None) -> AcquisitionDecision:
    """Classify one video using only the supplied observations and policy."""
    current = now or datetime.now(timezone.utc)
    policy_active, policy_reason = _policy_state(video.policy, video, current)
    cohere = _cohere_readiness(video, policy_active)

    def decision(
        status: WorkflowStatus,
        reason: str,
        next_action: str,
        required_actions: Sequence[str] = (),
        timestamp_mode: str = "unknown",
    ) -> AcquisitionDecision:
        return AcquisitionDecision(
            video_id=video.video_id,
            status=status,
            reason=reason,
            next_action=next_action,
            required_actions=tuple(required_actions),
            policy_reference=video.policy.policy_reference if video.policy else None,
            policy_active=policy_active,
            availability_checked=video.availability_checked,
            transcript_available=video.transcript_available,
            timestamp_mode=timestamp_mode,
            cohere=cohere,
        )

    if video.usage_denied or policy_reason == "source_policy_revoked":
        return decision(
            WorkflowStatus.REJECTED,
            "usage_rights_denied" if video.usage_denied else "source_policy_revoked",
            "stop_and_record_rejection",
            ("record_rejection_reason",),
        )

    if not video.availability_checked and not video.transcript_acquired:
        return decision(
            WorkflowStatus.METADATA_ONLY,
            "transcript_availability_not_checked",
            "check_publisher_and_youtube_captions",
            ("check_publisher_transcript", "check_youtube_caption"),
        )

    if video.transcript_acquired:
        timestamp_mode = "segment_timestamps" if video.transcript_has_timestamps else "video_link_only"
        if not policy_active:
            return decision(
                WorkflowStatus.AWAITING_USAGE_REVIEW,
                f"transcript_acquired_but_{policy_reason}",
                "review_source_level_usage_policy",
                ("review_documented_policy", "record_reviewer_decision"),
                timestamp_mode,
            )
        if not video.transcript_indexed:
            return decision(
                WorkflowStatus.READY_FOR_RAG,
                "transcript_indexed_pending_and_usage_policy_active",
                "index_transcript_chunks",
                ("generate_embeddings", "index_chunks"),
                timestamp_mode,
            )
        return decision(
            WorkflowStatus.INDEXED,
            "transcript_indexed_and_usage_policy_active",
            "none",
            (),
            timestamp_mode,
        )

    if video.transcript_available:
        if not policy_active:
            return decision(
                WorkflowStatus.AWAITING_USAGE_REVIEW,
                f"transcript_available_but_{policy_reason}",
                "review_source_level_usage_policy",
                ("review_documented_policy", "record_reviewer_decision"),
            )
        return decision(
            WorkflowStatus.TRANSCRIPT_AVAILABLE,
            "transcript_observed_and_usage_policy_active",
            "acquire_and_normalize_transcript",
            ("acquire_transcript", "preserve_timestamps", "normalize_transcript"),
            "segment_timestamps" if video.transcript_has_timestamps is not False else "video_link_only",
        )

    if not video.media_available or not video.media_authorized:
        return decision(
            WorkflowStatus.AWAITING_MEDIA_PERMISSION,
            "no_authorized_media_available",
            "obtain_or_authorize_media",
            ("confirm_media_source", "record_media_permission"),
        )

    if not video.processing_job_approved or not video.processing_service_approved:
        return decision(
            WorkflowStatus.AWAITING_PROCESSING_APPROVAL,
            "media_authorized_but_provider_job_not_approved",
            "approve_cohere_job_and_service",
            ("approve_transcription_job", "approve_processing_service"),
        )

    if not policy_active:
        return decision(
            WorkflowStatus.AWAITING_USAGE_REVIEW,
            f"processing_ready_but_{policy_reason}",
            "review_source_level_usage_policy",
            ("review_documented_policy", "record_reviewer_decision"),
        )

    return decision(
        WorkflowStatus.TRANSCRIPTION_REQUIRED,
        "media_authorized_and_processing_approved",
        "run_approved_cohere_transcription",
        ("transcribe_with_cohere", "normalize_transcript", "mark_timestamp_availability"),
    )


def select_source_policy(
    policies: Iterable[SourcePolicy],
    video: VideoObservation,
    *,
    now: datetime | None = None,
) -> tuple[SourcePolicy | None, str]:
    """Choose the most specific active policy; never auto-authorize an unknown source."""
    current = now or datetime.now(timezone.utc)
    matches: list[tuple[int, datetime, SourcePolicy]] = []
    for policy in policies:
        if not policy.matches(video):
            continue
        if not policy.is_active(now=current):
            continue
        if not policy.allows(REQUIRED_RAG_OPERATIONS):
            continue
        specificity = {"video": 3, "channel": 2, "publisher": 1}[policy.policy_scope]
        matches.append((specificity, policy.reviewed_at or current, policy))
    if not matches:
        return None, "no_matching_active_source_policy"
    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return matches[0][2], "matched_source_level_policy"


@dataclass(frozen=True, slots=True)
class NormalizedSegment:
    sequence: int
    text: str
    start_ms: int | None = None
    end_ms: int | None = None
    speaker_label: str | None = None
    discourse_role: str = "unknown"

    def __post_init__(self) -> None:
        if self.sequence < 0:
            raise ValueError("segment sequence must be non-negative")
        if not self.text.strip():
            raise ValueError("segment text must not be empty")
        if self.start_ms is None and self.end_ms is not None:
            raise ValueError("end_ms cannot be set without start_ms")
        if self.start_ms is not None:
            if self.start_ms < 0:
                raise ValueError("start_ms must be non-negative")
            if self.end_ms is not None and self.end_ms < self.start_ms:
                raise ValueError("end_ms must be greater than or equal to start_ms")

    @property
    def has_timestamp(self) -> bool:
        return self.start_ms is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "speaker_label": self.speaker_label,
            "discourse_role": self.discourse_role,
        }


@dataclass(frozen=True, slots=True)
class NormalizedTranscript:
    text: str
    language: str
    provenance: str
    segments: tuple[NormalizedSegment, ...]
    timestamps_available: bool
    access_route: str
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("transcript text must not be empty")
        if not self.segments:
            raise ValueError("at least one transcript segment is required")
        if self.timestamps_available != all(segment.has_timestamp for segment in self.segments):
            raise ValueError("timestamps_available must match the segment offsets")

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "provenance": self.provenance,
            "segments": [segment.as_dict() for segment in self.segments],
            "timestamps_available": self.timestamps_available,
            "access_route": self.access_route,
            "notes": self.notes,
        }

    def to_authorized_record(
        self,
        *,
        video_id: str,
        original_url: str,
        title: str,
        channel_name: str,
        channel_id: str = "",
        published_at: str = "",
        policy: SourcePolicy,
    ) -> dict[str, Any]:
        """Build the existing authorized-transcript record from a reviewed policy."""
        if not policy.is_active():
            raise PermissionError("source policy is not active")
        if not policy.allows(REQUIRED_RAG_OPERATIONS):
            raise PermissionError("source policy does not cover all RAG operations")
        return {
            "source": {
                "video_id": video_id,
                "original_url": original_url,
                "title": title,
                "channel_name": channel_name,
                "channel_id": channel_id,
                "published_at": published_at,
                "language": self.language,
            },
            "transcript": {
                "language": self.language,
                "provenance": self.provenance,
                "segments": [
                    {
                        "sequence": segment.sequence,
                        "start_ms": segment.start_ms,
                        "end_ms": segment.end_ms,
                        "text": segment.text,
                        "speaker_label": segment.speaker_label,
                        "discourse_role": segment.discourse_role,
                    }
                    for segment in self.segments
                ],
                "text": self.text,
                "timestamps_available": self.timestamps_available,
            },
            "authorization": {
                "status": "authorized",
                "basis": policy.authorization_basis,
                "grant_reference": grant_reference_for_policy(policy, video_id),
                "granted_by": policy.reviewer,
                "license_reference": policy.policy_reference,
                "evidence_url": policy.evidence_url,
                "retention_policy": policy.retention_policy,
                "retention_until": policy.retention_until.isoformat() if policy.retention_until else None,
                "allowed_operations": list(policy.allowed_operations),
                "expires_at": policy.expires_at.isoformat() if policy.expires_at else None,
            },
        }


def grant_reference_for_policy(policy: SourcePolicy, video_id: str) -> str:
    if not policy.policy_reference.strip():
        raise ValueError("policy_reference is required")
    if not video_id.strip():
        raise ValueError("video_id is required")
    return f"{policy.policy_reference}:{video_id}"


def normalize_transcript_payload(
    payload: Mapping[str, Any],
    *,
    access_route: str,
    provenance: str = "public_youtube_transcript_ui",
    language: str = "ar",
    timestamps_available: bool | None = None,
) -> NormalizedTranscript:
    """Normalize publisher, caption, or Cohere output without inventing timecodes.

    A plain-text payload becomes one untimed segment and is explicitly marked
    ``timestamps_available=False``. A timed payload keeps the supplied offsets.
    """
    text = normalize_transcript_text(str(payload.get("text") or ""))
    raw_segments = payload.get("segments")
    segments: list[NormalizedSegment] = []

    if isinstance(raw_segments, Sequence) and not isinstance(raw_segments, (str, bytes)) and raw_segments:
        for index, raw in enumerate(raw_segments):
            if not isinstance(raw, Mapping):
                raise ValueError(f"segment {index} must be an object")
            segment_text = normalize_transcript_text(str(raw.get("text") or ""))
            if not segment_text:
                continue
            start_ms = raw.get("start_ms")
            end_ms = raw.get("end_ms")
            if start_ms is not None and (not isinstance(start_ms, int) or isinstance(start_ms, bool)):
                raise ValueError(f"segment {index} start_ms must be an integer or null")
            if end_ms is not None and (not isinstance(end_ms, int) or isinstance(end_ms, bool)):
                raise ValueError(f"segment {index} end_ms must be an integer or null")
            segments.append(NormalizedSegment(
                sequence=int(raw.get("sequence", index)),
                text=segment_text,
                start_ms=start_ms,
                end_ms=end_ms,
                speaker_label=(str(raw["speaker_label"]).strip() or None) if raw.get("speaker_label") is not None else None,
                discourse_role=str(raw.get("discourse_role") or "unknown"),
            ))
    elif text:
        segments.append(NormalizedSegment(sequence=0, text=text))
    else:
        raise ValueError("transcript payload must contain text or non-empty segments")

    observed_timestamps = all(segment.has_timestamp for segment in segments)
    if timestamps_available is None:
        timestamps_available = observed_timestamps
    if timestamps_available and not observed_timestamps:
        raise ValueError("timestamps_available=True requires start_ms on every segment")
    if not timestamps_available and any(segment.has_timestamp for segment in segments):
        raise ValueError("timestamps_available=False cannot be combined with segment offsets")

    normalized_text = normalize_transcript_text(
        str(payload.get("text") or "\n".join(segment.text for segment in segments))
    )
    if not normalized_text:
        normalized_text = normalize_transcript_text("\n".join(segment.text for segment in segments))
    return NormalizedTranscript(
        text=normalized_text,
        language=language,
        provenance=provenance,
        segments=tuple(segments),
        timestamps_available=timestamps_available,
        access_route=access_route,
        notes="" if timestamps_available else "The provider returned plain text; no timestamps were invented.",
    )


def acquisition_summary(decisions: Sequence[AcquisitionDecision]) -> dict[str, Any]:
    counts: dict[str, int] = {status.value: 0 for status in WorkflowStatus}
    for decision in decisions:
        counts[decision.status.value] += 1
    return {
        "total": len(decisions),
        "by_status": counts,
        "ready_for_rag": counts[WorkflowStatus.READY_FOR_RAG.value],
        "indexed": counts[WorkflowStatus.INDEXED.value],
        "awaiting_review": (
            counts[WorkflowStatus.AWAITING_USAGE_REVIEW.value]
            + counts[WorkflowStatus.AWAITING_MEDIA_PERMISSION.value]
            + counts[WorkflowStatus.AWAITING_PROCESSING_APPROVAL.value]
        ),
    }
