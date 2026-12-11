"""Offline-only assessment of cached YouTube transcript acquisition state.

This module never contacts YouTube. A caption track or a public transcript view
is an availability observation only; neither observation grants reuse rights.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "youtube_api_metadata"


class AcquisitionStatus(str, Enum):
    METADATA_ONLY = "metadata_only"
    TRANSCRIPT_AVAILABLE_PUBLICLY = "transcript_available_publicly"
    TRANSCRIPT_AVAILABLE_OFFICIAL_API = "transcript_available_official_api"
    TRANSCRIPT_UNAVAILABLE = "transcript_unavailable"
    TRANSCRIPT_AVAILABLE_BUT_REUSE_UNVERIFIED = "transcript_available_but_reuse_unverified"
    TRANSCRIPT_AUTHORIZED_FOR_RAG = "transcript_authorized_for_rag"
    TRANSCRIPT_ACQUISITION_BLOCKED = "transcript_acquisition_blocked"


@dataclass(frozen=True, slots=True)
class AcquisitionAssessment:
    video_id: str
    title: str
    channel: str
    channel_id: str
    published_at: str
    url: str
    status: AcquisitionStatus
    availability_checked: bool
    transcript_available: bool | None
    arabic_track_available: bool | None
    manual_or_auto: str | None
    access_route: str | None
    reuse_permission_verified: bool
    reason: str

    def as_dict(self) -> dict[str, Any]:
        result = dict(self.__dict__) if hasattr(self, "__dict__") else {
            field: getattr(self, field) for field in self.__dataclass_fields__
        }
        result["status"] = self.status.value
        return result


def load_cached_videos(cache_dir: Path = DEFAULT_CACHE_DIR, *,
                       now: datetime | None = None) -> list[dict[str, Any]]:
    """Read current metadata records from local JSON cache; no refresh/network."""
    current = now or datetime.now(timezone.utc)
    videos: list[dict[str, Any]] = []
    for cache_path in Path(cache_dir).glob("*.json"):
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        records = payload.get("videos", {})
        if not isinstance(records, dict):
            continue
        for video in records.values():
            if not isinstance(video, dict) or not video.get("video_id"):
                continue
            try:
                expiry = datetime.fromisoformat(str(video.get("expires_at", "")).replace("Z", "+00:00"))
            except ValueError:
                continue
            if expiry.tzinfo is None or expiry <= current:
                continue
            item = dict(video)
            item.setdefault("channel_title", payload.get("channel_title") or "YouTube")
            item.setdefault("channel_id", payload.get("channel_id") or "")
            videos.append(item)
    videos.sort(key=lambda row: str(row.get("published_at") or ""), reverse=True)
    return videos


def assess_transcript_availability(
    video: Mapping[str, Any], *,
    public_transcript_visible: bool | None = None,
    official_caption_tracks: Sequence[Mapping[str, Any]] | None = None,
    official_download_permission: bool = False,
    reuse_permission_documented: bool = False,
    reviewed_rag_grant_active: bool = False,
    transcript_ingested_and_indexed: bool = False,
    local_media_available: bool = False,
    local_media_authorized: bool = False,
) -> AcquisitionAssessment:
    """Classify explicitly supplied observations; no argument is auto-discovered.

    `reviewed_rag_grant_active` may only be set by a caller that independently
    verified the reviewed database grant. This offline assessor never queries
    grants and defaults that input to false.
    """
    tracks = list(official_caption_tracks) if official_caption_tracks is not None else None
    checked = public_transcript_visible is not None or tracks is not None
    available = (bool(public_transcript_visible) or bool(tracks)) if checked else None
    arabic = None
    manual_or_auto = None
    if tracks is not None:
        def track_value(track: Mapping[str, Any], *keys: str) -> str:
            snippet = track.get("snippet") if isinstance(track.get("snippet"), Mapping) else {}
            return next((str(track.get(key) or snippet.get(key) or "") for key in keys
                         if track.get(key) or snippet.get(key)), "")

        arabic_tracks = [track for track in tracks if track_value(track, "language", "languageCode").lower().startswith("ar")]
        arabic = bool(arabic_tracks)
        kinds = {track_value(track, "trackKind").upper() for track in arabic_tracks}
        if "ASR" in kinds:
            manual_or_auto = "automatically_generated"
        elif arabic_tracks and "STANDARD" in kinds:
            manual_or_auto = "manually_uploaded_or_publisher_supplied"

    if transcript_ingested_and_indexed and reviewed_rag_grant_active and reuse_permission_documented:
        status = AcquisitionStatus.TRANSCRIPT_AUTHORIZED_FOR_RAG
        reason = "A reviewed active grant and completed ingestion/indexing were asserted by the caller."
    elif available and tracks is not None and not official_download_permission:
        status = AcquisitionStatus.TRANSCRIPT_ACQUISITION_BLOCKED
        reason = "Official caption tracks were observed, but official download permission was not established."
    elif available and not reuse_permission_documented:
        status = AcquisitionStatus.TRANSCRIPT_AVAILABLE_BUT_REUSE_UNVERIFIED
        reason = "Availability was observed, but transcript storage and RAG reuse permission are not established."
    elif available and tracks is not None and official_download_permission and reuse_permission_documented:
        status = AcquisitionStatus.TRANSCRIPT_AVAILABLE_OFFICIAL_API
        reason = "An official track and the required download permission were observed; ingestion still needs a reviewed RAG grant."
    elif available and public_transcript_visible and reuse_permission_documented:
        status = AcquisitionStatus.TRANSCRIPT_AVAILABLE_PUBLICLY
        reason = "A public transcript view and separate documented reuse permission were observed."
    elif checked and not available and not (local_media_available and local_media_authorized):
        status = AcquisitionStatus.TRANSCRIPT_UNAVAILABLE
        reason = "The supplied official/public checks found no transcript and no authorized local media was supplied."
    elif local_media_available and not local_media_authorized:
        status = AcquisitionStatus.TRANSCRIPT_ACQUISITION_BLOCKED
        reason = "Local media exists, but its authorization for processing is unverified."
    elif local_media_available and local_media_authorized:
        status = AcquisitionStatus.TRANSCRIPT_ACQUISITION_BLOCKED
        reason = "Authorized local media may be transcribed only after a separately approved provider job."
    else:
        status = AcquisitionStatus.METADATA_ONLY
        reason = "Cached metadata exists; transcript availability has not been checked through an official/public method."

    return AcquisitionAssessment(
        video_id=str(video.get("video_id") or ""), title=str(video.get("title") or ""),
        channel=str(video.get("channel_title") or ""), channel_id=str(video.get("channel_id") or ""),
        published_at=str(video.get("published_at") or ""), url=str(video.get("original_url") or ""),
        status=status, availability_checked=checked, transcript_available=available,
        arabic_track_available=arabic, manual_or_auto=manual_or_auto, access_route=(
            "official_youtube_captions_api" if tracks is not None else
            "public_youtube_transcript_ui" if public_transcript_visible else None
        ), reuse_permission_verified=bool(reuse_permission_documented), reason=reason,
    )


def assess_cached_candidates(limit: int = 5, *, cache_dir: Path = DEFAULT_CACHE_DIR) -> list[AcquisitionAssessment]:
    """Return a small recent shortlist, conservatively classified as metadata only."""
    if not 1 <= int(limit) <= 5:
        raise ValueError("candidate limit must be between 1 and 5")
    rows = load_cached_videos(cache_dir)
    by_channel: dict[str, list[dict[str, Any]]] = {}
    for video in rows:
        by_channel.setdefault(str(video.get("channel_id") or "unknown"), []).append(video)
    channel_order = sorted(by_channel, key=lambda channel: by_channel[channel][0].get("published_at") or "", reverse=True)
    selected: list[dict[str, Any]] = []
    while len(selected) < int(limit):
        added = False
        for channel in channel_order:
            if len(selected) >= int(limit):
                break
            offset = sum(1 for row in selected if str(row.get("channel_id") or "unknown") == channel)
            if offset < len(by_channel[channel]):
                selected.append(by_channel[channel][offset])
                added = True
        if not added:
            break
    selected.sort(key=lambda row: str(row.get("published_at") or ""), reverse=True)
    return [assess_transcript_availability(video) for video in selected]
