"""Automatic, permission-aware transcript acquisition orchestration.

The runner follows a fixed priority order:

1. publisher-provided transcript
2. YouTube caption/transcript
3. approved Cohere transcription of authorized local media

It never contacts a remote service by itself. Callers inject adapters only after
the corresponding acquisition route has been approved. A successful acquisition
is deliberately separate from usage permission: the result is classified as
awaiting_usage_review unless a genuinely reviewed source policy covers every
required RAG operation.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from src.transcript_ingestion import normalize_transcript_text, parse_transcript_file
from src.transcript_validation import TranscriptQualityReport, validate_transcript_file
from src.youtube_acquisition_workflow import (
    AcquisitionDecision,
    SourcePolicy,
    VideoObservation,
    WorkflowStatus,
    decide_acquisition,
    normalize_transcript_payload,
)

CORE_REQUIRED_OPERATIONS = frozenset({"retain", "embed", "retrieve", "display", "aggregate"})
ARABIC_RANGE = ("\u0600", "\u06ff")


class AcquisitionMethod(str, Enum):
    PUBLISHER_TRANSCRIPT = "publisher_transcript"
    YOUTUBE_CAPTION = "youtube_caption"
    COHERE_ASR = "cohere"


class AttemptOutcome(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class AcquisitionAttempt:
    method: str
    outcome: str
    reason: str
    started_at: str
    finished_at: str
    provider: str = ""
    model: str = ""
    retry_count: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "outcome": self.outcome,
            "reason": self.reason,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "provider": self.provider,
            "model": self.model,
            "retry_count": self.retry_count,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class AcquiredTranscript:
    text: str
    language: str
    provenance: str
    segments: tuple[Mapping[str, Any], ...]
    method: str
    source_url: str = ""
    provider: str = ""
    model: str = ""
    processing_seconds: float | None = None
    timestamps_available: bool | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_payload(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "provenance": self.provenance,
            "segments": [dict(segment) for segment in self.segments],
            "timestamps_available": self.timestamps_available,
        }


@dataclass(frozen=True, slots=True)
class AcquisitionOutcome:
    video_id: str
    status: WorkflowStatus
    reason: str
    next_action: str
    required_actions: tuple[str, ...]
    method: str | None
    transcript: Mapping[str, Any] | None
    attempts: tuple[AcquisitionAttempt, ...]
    policy_reference: str | None
    policy_active: bool
    usage_review_required: bool
    can_index: bool
    validation: Mapping[str, Any] | None = None
    provider: str = ""
    model: str = ""
    processing_seconds: float | None = None
    source_url: str = ""
    provenance: str = ""
    timestamp_mode: str = "unknown"
    synthetic_policy_ignored: bool = False
    notes: str = ""
    media_available: bool = False
    media_authorized: bool = False
    processing_job_approved: bool = False
    processing_service_approved: bool = False

    @property
    def indexed(self) -> bool:
        return self.status is WorkflowStatus.INDEXED

    @property
    def ready_for_rag(self) -> bool:
        return self.status in {WorkflowStatus.READY_FOR_RAG, WorkflowStatus.INDEXED}

    def as_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "status": self.status.value,
            "reason": self.reason,
            "next_action": self.next_action,
            "required_actions": list(self.required_actions),
            "method": self.method,
            "transcript": dict(self.transcript) if self.transcript else None,
            "attempts": [attempt.as_dict() for attempt in self.attempts],
            "policy_reference": self.policy_reference,
            "policy_active": self.policy_active,
            "usage_review_required": self.usage_review_required,
            "can_index": self.can_index,
            "ready_for_rag": self.ready_for_rag,
            "indexed": self.indexed,
            "validation": dict(self.validation) if self.validation else None,
            "provider": self.provider,
            "model": self.model,
            "processing_seconds": self.processing_seconds,
            "source_url": self.source_url,
            "provenance": self.provenance,
            "timestamp_mode": self.timestamp_mode,
            "synthetic_policy_ignored": self.synthetic_policy_ignored,
            "notes": self.notes,
        }


class TranscriptAdapter(Protocol):
    method: str
    provider: str
    model: str

    def acquire(self, video: Mapping[str, Any]) -> AcquiredTranscript:
        """Return a transcript or raise; the caller records the failure."""


@dataclass(slots=True)
class LocalTranscriptAdapter:
    """Use a locally supplied publisher or YouTube transcript file."""

    path: str | Path
    method: str = AcquisitionMethod.YOUTUBE_CAPTION.value
    provenance: str = "public_youtube_transcript_ui"
    source_url: str = ""
    provider: str = "local_file"
    model: str = ""
    language: str = "ar"

    def acquire(self, video: Mapping[str, Any]) -> AcquiredTranscript:
        segments = parse_transcript_file(self.path)
        payload_segments = [
            {
                "sequence": segment.sequence,
                "start_ms": segment.start_ms,
                "end_ms": segment.end_ms,
                "text": segment.text,
                "speaker_label": segment.speaker_label,
                "discourse_role": segment.discourse_role.value,
            }
            for segment in segments
        ]
        text = "\n".join(segment.text for segment in segments)
        return AcquiredTranscript(
            text=text,
            language=self.language,
            provenance=self.provenance,
            segments=tuple(payload_segments),
            method=self.method,
            source_url=self.source_url or str(video.get("original_url") or ""),
            provider=self.provider,
            model=self.model,
            timestamps_available=all(segment["start_ms"] is not None for segment in payload_segments),
            metadata={"local_path": str(self.path)},
        )


@dataclass(slots=True)
class CallableTranscriptAdapter:
    """Wrap an already approved acquisition callable (publisher API, caption cache, ...)."""

    acquirer: Callable[[Mapping[str, Any]], AcquiredTranscript]
    method: str
    provider: str = ""
    model: str = ""

    def acquire(self, video: Mapping[str, Any]) -> AcquiredTranscript:
        result = self.acquirer(video)
        if not isinstance(result, AcquiredTranscript):
            raise TypeError("transcript adapter must return AcquiredTranscript")
        return result


@dataclass(slots=True)
class CohereMediaAdapter:
    """Reuse the existing opt-in Cohere adapter for one approved media file."""

    adapter: Any
    media_path: str | Path
    max_seconds: int = 600
    retries: int = 1
    job_approved: bool = False
    media_authorized: bool = False
    service_approved: bool = False
    method: str = AcquisitionMethod.COHERE_ASR.value
    provider: str = "cohere"
    model: str = ""

    def acquire(self, video: Mapping[str, Any]) -> AcquiredTranscript:
        result = self.adapter.transcribe(
            self.media_path,
            max_seconds=self.max_seconds,
            job_approved=self.job_approved,
            media_authorized=self.media_authorized,
            service_approved=self.service_approved,
        )
        segments = getattr(result, "segments", None)
        if isinstance(segments, Sequence) and not isinstance(segments, (str, bytes)) and segments:
            normalized_segments = []
            for index, raw in enumerate(segments):
                if not isinstance(raw, Mapping):
                    raise ValueError(f"Cohere segment {index} must be an object")
                normalized_segments.append({
                    "sequence": int(raw.get("sequence", index)),
                    "start_ms": raw.get("start_ms"),
                    "end_ms": raw.get("end_ms"),
                    "text": normalize_transcript_text(str(raw.get("text") or "")),
                    "speaker_label": raw.get("speaker_label"),
                    "discourse_role": str(raw.get("discourse_role") or "unknown"),
                })
            text = "\n".join(segment["text"] for segment in normalized_segments)
            timed = all(segment["start_ms"] is not None for segment in normalized_segments)
        else:
            text = normalize_transcript_text(str(getattr(result, "text", "") or ""))
            normalized_segments = [{
                "sequence": 0,
                "start_ms": None,
                "end_ms": None,
                "text": text,
                "speaker_label": None,
                "discourse_role": "unknown",
            }]
            timed = False
        if not text:
            raise ValueError("Cohere returned empty transcript text")
        return AcquiredTranscript(
            text=text,
            language=str(getattr(result, "language", "ar") or "ar"),
            provenance=str(getattr(result, "provenance", "asr_from_authorized_audio") or "asr_from_authorized_audio"),
            segments=tuple(normalized_segments),
            method=self.method,
            source_url=str(video.get("original_url") or ""),
            provider=self.provider,
            model=self.model or str(getattr(result, "engine", "") or ""),
            processing_seconds=getattr(result, "seconds", None),
            timestamps_available=timed,
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _attempt(method: str, outcome: AttemptOutcome, reason: str, started: str,
             provider: str = "", model: str = "", retry_count: int = 0,
             metadata: Mapping[str, Any] | None = None) -> AcquisitionAttempt:
    return AcquisitionAttempt(
        method=method,
        outcome=outcome.value,
        reason=reason,
        started_at=started,
        finished_at=_now_iso(),
        provider=provider,
        model=model,
        retry_count=retry_count,
        metadata=dict(metadata or {}),
    )


def _policy_allows(policy: SourcePolicy | None, video: VideoObservation, *, now: datetime) -> bool:
    if policy is None or not policy.is_active(now=now) or not policy.matches(video):
        return False
    return policy.allows(CORE_REQUIRED_OPERATIONS)


def _has_arabic(text: str) -> bool:
    return any(ARABIC_RANGE[0] <= char <= ARABIC_RANGE[1] for char in text)


def _run_adapter(adapter: TranscriptAdapter, video: Mapping[str, Any], method: str,
                 attempts: list[AcquisitionAttempt]) -> AcquiredTranscript | None:
    started = _now_iso()
    try:
        transcript = adapter.acquire(video)
    except Exception as exc:  # adapter failures are data, not crashes
        attempts.append(_attempt(method, AttemptOutcome.FAILED, f"{type(exc).__name__}: {exc}", started,
                                 provider=getattr(adapter, "provider", ""),
                                 model=getattr(adapter, "model", "")))
        return None
    attempts.append(_attempt(method, AttemptOutcome.SUCCEEDED, "transcript_acquired", started,
                             provider=getattr(adapter, "provider", ""),
                             model=getattr(adapter, "model", ""),
                             metadata={"segments": len(transcript.segments)}))
    return transcript


def _run_cohere(adapter: CohereMediaAdapter, video: Mapping[str, Any],
                attempts: list[AcquisitionAttempt]) -> AcquiredTranscript | None:
    started = _now_iso()
    last_error = ""
    retries = max(0, int(adapter.retries))
    for retry in range(retries + 1):
        try:
            transcript = adapter.acquire(video)
        except PermissionError as exc:
            attempts.append(_attempt(adapter.method, AttemptOutcome.SKIPPED, f"permission_denied: {exc}",
                                     started, provider=adapter.provider, model=adapter.model))
            return None
        except Exception as exc:  # transient provider failure
            last_error = f"{type(exc).__name__}: {exc}"
            if retry < retries:
                time.sleep(0)
                continue
            attempts.append(_attempt(adapter.method, AttemptOutcome.FAILED, last_error, started,
                                     provider=adapter.provider, model=adapter.model,
                                     retry_count=retry, metadata={"attempts": retry + 1}))
            return None
        attempts.append(_attempt(adapter.method, AttemptOutcome.SUCCEEDED, "transcript_acquired", started,
                                 provider=adapter.provider, model=adapter.model,
                                 retry_count=retry, metadata={"attempts": retry + 1}))
        return transcript
    return None


def _validate_acquired(transcript: AcquiredTranscript, *, video_id: str,
                       uncertain_terms: Sequence[str] = ()) -> tuple[Any, TranscriptQualityReport | None]:
    payload = transcript.as_payload()
    normalized = normalize_transcript_payload(
        payload,
        access_route=transcript.method,
        provenance=transcript.provenance,
        language=transcript.language,
        timestamps_available=transcript.timestamps_available,
    )
    if not _has_arabic(normalized.text):
        raise ValueError("acquired transcript does not contain Arabic text")
    local_path = (transcript.metadata or {}).get("local_path")
    report = None
    if local_path and Path(local_path).is_file():
        report = validate_transcript_file(
            local_path,
            video_id=video_id,
            provenance=transcript.provenance,
            language=transcript.language,
        )
        if not report.valid:
            raise ValueError("local transcript failed validation: " + ", ".join(report.errors))
    return normalized, report


def acquire_video_transcript(
    video: Mapping[str, Any],
    *,
    publisher_adapter: TranscriptAdapter | None = None,
    youtube_adapter: TranscriptAdapter | None = None,
    cohere_adapter: CohereMediaAdapter | None = None,
    policy: SourcePolicy | None = None,
    transcript_indexed: bool = False,
    allow_cohere: bool = False,
    media_available: bool | None = None,
    media_authorized: bool | None = None,
    processing_job_approved: bool | None = None,
    processing_service_approved: bool | None = None,
    usage_denied: bool = False,
    now: datetime | None = None,
) -> AcquisitionOutcome:
    """Acquire one transcript using the first permitted, successful route."""
    current = now or datetime.now(timezone.utc)
    video_id = str(video.get("video_id") or "")
    if not video_id:
        raise ValueError("video_id is required")
    method_values = {method.value for method in AcquisitionMethod}
    for adapter, label in ((publisher_adapter, "publisher_adapter"), (youtube_adapter, "youtube_adapter")):
        if adapter is not None and getattr(adapter, "method", "") not in method_values:
            raise ValueError(f"{label}.method must be one of {sorted(method_values)}")

    observation = VideoObservation(
        video_id=video_id,
        title=str(video.get("title") or ""),
        channel_name=str(video.get("channel_title") or video.get("channel_name") or ""),
        channel_id=str(video.get("channel_id") or ""),
        publisher_name=str(video.get("publisher_name") or ""),
        published_at=str(video.get("published_at") or ""),
        video_url=str(video.get("original_url") or video.get("video_url") or ""),
        publisher_transcript_available=bool(publisher_adapter is not None),
        youtube_caption_available=bool(youtube_adapter is not None),
        transcript_indexed=transcript_indexed,
        media_available=bool(media_available),
        media_authorized=bool(media_authorized),
        processing_job_approved=bool(processing_job_approved),
        processing_service_approved=bool(processing_service_approved),
        processing_provider="cohere",
        usage_denied=usage_denied,
        policy=policy,
    )
    policy_active = _policy_allows(policy, observation, now=current)
    synthetic_policy_ignored = bool(policy and policy.policy_reference.upper().startswith("DEMO-SYNTHETIC"))
    if synthetic_policy_ignored:
        policy_active = False

    if usage_denied or (policy is not None and policy.status == "revoked"):
        return AcquisitionOutcome(
            video_id=video_id,
            status=WorkflowStatus.REJECTED,
            reason="usage_rights_denied" if usage_denied else "source_policy_revoked",
            next_action="stop_and_record_rejection",
            required_actions=("record_rejection_reason",),
            method=None,
            transcript=None,
            attempts=(),
            policy_reference=policy.policy_reference if policy else None,
            policy_active=False,
            usage_review_required=False,
            can_index=False,
            synthetic_policy_ignored=synthetic_policy_ignored,
            media_available=bool(media_available),
            media_authorized=bool(media_authorized),
            processing_job_approved=bool(processing_job_approved),
            processing_service_approved=bool(processing_service_approved),
        )

    attempts: list[AcquisitionAttempt] = []
    acquired: AcquiredTranscript | None = None

    if publisher_adapter is not None:
        acquired = _run_adapter(publisher_adapter, video, AcquisitionMethod.PUBLISHER_TRANSCRIPT.value, attempts)
    if acquired is None and youtube_adapter is not None:
        acquired = _run_adapter(youtube_adapter, video, AcquisitionMethod.YOUTUBE_CAPTION.value, attempts)

    media_ready = bool(media_available and media_authorized)
    processing_ready = bool(media_ready and processing_job_approved and processing_service_approved)
    if acquired is None and allow_cohere and cohere_adapter is not None:
        if not processing_ready:
            attempts.append(_attempt(
                cohere_adapter.method,
                AttemptOutcome.SKIPPED,
                "missing_media_permission" if not media_ready else "missing_processing_approval",
                _now_iso(),
                provider=cohere_adapter.provider,
                model=cohere_adapter.model,
            ))
        else:
            acquired = _run_cohere(cohere_adapter, video, attempts)

    if acquired is not None:
        try:
            normalized, report = _validate_acquired(acquired, video_id=video_id)
        except (ValueError, PermissionError) as exc:
            return AcquisitionOutcome(
                video_id=video_id,
                status=WorkflowStatus.REJECTED,
                reason=f"transcript_validation_failed: {exc}",
                next_action="repair_or_replace_transcript",
                required_actions=("fix_transcript_validation",),
                method=acquired.method,
                transcript=None,
                attempts=tuple(attempts),
                policy_reference=policy.policy_reference if policy else None,
                policy_active=policy_active,
                usage_review_required=False,
                can_index=False,
                validation=report.as_dict() if report else None,
                synthetic_policy_ignored=synthetic_policy_ignored,
                media_available=bool(media_available),
                media_authorized=bool(media_authorized),
                processing_job_approved=bool(processing_job_approved),
                processing_service_approved=bool(processing_service_approved),
            )

        timestamp_mode = "segment_timestamps" if normalized.timestamps_available else "video_link_only"
        transcript_payload = normalized.as_dict()
        if not policy_active:
            return AcquisitionOutcome(
                video_id=video_id,
                status=WorkflowStatus.AWAITING_USAGE_REVIEW,
                reason=(
                    "transcript_acquired_but_synthetic_demo_policy_is_not_authorization"
                    if synthetic_policy_ignored else "transcript_acquired_but_no_documented_active_policy"
                ),
                next_action="record_reviewed_source_level_policy",
                required_actions=(
                    "review_documented_policy",
                    "record_authorized_policy_with_all_rag_operations",
                    "provide_https_evidence_url",
                    "record_reviewer_and_reviewed_at",
                ),
                method=acquired.method,
                transcript=transcript_payload,
                attempts=tuple(attempts),
                policy_reference=policy.policy_reference if policy else None,
                policy_active=False,
                usage_review_required=True,
                can_index=False,
                validation=report.as_dict() if report else None,
                provider=acquired.provider,
                model=acquired.model,
                processing_seconds=acquired.processing_seconds,
                source_url=acquired.source_url,
                provenance=acquired.provenance,
                timestamp_mode=timestamp_mode,
                synthetic_policy_ignored=synthetic_policy_ignored,
                media_available=bool(media_available),
                media_authorized=bool(media_authorized),
                processing_job_approved=bool(processing_job_approved),
                processing_service_approved=bool(processing_service_approved),
            )

        status = WorkflowStatus.INDEXED if transcript_indexed else WorkflowStatus.READY_FOR_RAG
        return AcquisitionOutcome(
            video_id=video_id,
            status=status,
            reason="transcript_indexed_and_usage_policy_active" if transcript_indexed
            else "transcript_acquired_and_usage_policy_active",
            next_action="none" if transcript_indexed else "index_transcript_chunks",
            required_actions=() if transcript_indexed else ("generate_embeddings", "index_chunks"),
            method=acquired.method,
            transcript=transcript_payload,
            attempts=tuple(attempts),
            policy_reference=policy.policy_reference if policy else None,
            policy_active=True,
            usage_review_required=False,
            can_index=True,
            validation=report.as_dict() if report else None,
            provider=acquired.provider,
            model=acquired.model,
            processing_seconds=acquired.processing_seconds,
            source_url=acquired.source_url,
            provenance=acquired.provenance,
            timestamp_mode=timestamp_mode,
            synthetic_policy_ignored=synthetic_policy_ignored,
            media_available=bool(media_available),
            media_authorized=bool(media_authorized),
            processing_job_approved=bool(processing_job_approved),
            processing_service_approved=bool(processing_service_approved),
        )

    # No transcript was acquired. Report the farthest legitimate stage reached.
    if usage_denied or (policy is not None and policy.status == "revoked"):
        status, reason = WorkflowStatus.REJECTED, "usage_rights_denied"
    elif observation.transcript_available:
        status, reason = WorkflowStatus.TRANSCRIPT_AVAILABLE, "transcript_observed_but_acquisition_failed"
    elif not media_ready:
        status, reason = WorkflowStatus.AWAITING_MEDIA_PERMISSION, "no_authorized_media_available"
    elif not processing_ready:
        status, reason = WorkflowStatus.AWAITING_PROCESSING_APPROVAL, "media_authorized_but_provider_job_not_approved"
    elif not allow_cohere or cohere_adapter is None:
        status, reason = WorkflowStatus.AWAITING_PROCESSING_APPROVAL, "transcription_provider_not_invoked"
    else:
        status, reason = WorkflowStatus.TRANSCRIPTION_REQUIRED, "all_available_acquisition_routes_failed"

    return AcquisitionOutcome(
        video_id=video_id,
        status=status,
        reason=reason,
        next_action={
            WorkflowStatus.TRANSCRIPT_AVAILABLE: "retry_approved_transcript_acquisition",
            WorkflowStatus.AWAITING_MEDIA_PERMISSION: "obtain_or_authorize_media",
            WorkflowStatus.AWAITING_PROCESSING_APPROVAL: "approve_transcription_job_and_service",
            WorkflowStatus.TRANSCRIPTION_REQUIRED: "retry_approved_cohere_transcription",
            WorkflowStatus.REJECTED: "stop_and_record_rejection",
        }.get(status, "manual_review"),
        required_actions=(
            ("retry_transcript_acquisition",) if status is WorkflowStatus.TRANSCRIPT_AVAILABLE else
            ("confirm_media_source", "record_media_permission") if status is WorkflowStatus.AWAITING_MEDIA_PERMISSION else
            ("approve_transcription_job", "approve_processing_service") if status is WorkflowStatus.AWAITING_PROCESSING_APPROVAL else
            ("retry_transcription",) if status is WorkflowStatus.TRANSCRIPTION_REQUIRED else
            ("record_rejection_reason",)
        ),
        method=None,
        transcript=None,
        attempts=tuple(attempts),
        policy_reference=policy.policy_reference if policy else None,
        policy_active=policy_active,
        usage_review_required=False,
        can_index=False,
        synthetic_policy_ignored=synthetic_policy_ignored,
        media_available=bool(media_available),
        media_authorized=bool(media_authorized),
        processing_job_approved=bool(processing_job_approved),
        processing_service_approved=bool(processing_service_approved),
    )


def transcript_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
