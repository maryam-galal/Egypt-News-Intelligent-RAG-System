"""Public transcript acquisition orchestration and additive persistence.

The orchestrator tries publisher -> YouTube captions -> visible transcript UI ->
public audio + Cohere. One provider failure never aborts the remaining routes.
A successful transcript is stored in the existing source/transcript/chunk tables
and becomes immediately answerable through the existing RAG retrieval path.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlparse

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from src.authorized_transcript_pipeline import build_transcript_chunks, get_cached_video
from src.cohere_audio_transcription import (
    AudioChunk,
    CohereAudioTranscriber,
    CohereCombinedTranscript,
    CohereConfig,
    CohereEmptyTranscriptError,
    CohereFileResult,
    CohereTranscriptionError,
    wav_chunk,
)
from src.db_loader import get_db_config
from src.transcript_ingestion import normalize_transcript_text
from src.youtube_public_transcript import (
    AcquiredPublicTranscript,
    AudioBundle,
    PUBLIC_PROVENANCE,
    PublisherTranscriptProvider,
    TranscriptUnavailable,
    YouTubeAudioDownloader,
    YouTubeCaptionProvider,
    YouTubeVisibleTranscriptProvider,
    build_providers,
    detect_language,
    has_arabic,
)

logger = logging.getLogger("egypt_news.public_transcript_pipeline")

STATUS_LABELS_AR = {
    "metadata_only": "بيانات وصفية فقط",
    "transcript_available": "نص متاح",
    "transcription_required": "يلزم تفريغ صوتي أو إعادة محاولة",
    "awaiting_media_permission": "بانتظار إذن الوسائط",
    "awaiting_processing_approval": "بانتظار اعتماد المعالجة",
    "awaiting_usage_review": "بانتظار مراجعة الاستخدام",
    "ready_for_rag": "جاهز للاسترجاع",
    "indexed": "مفهرس وجاهز للاسترجاع",
    "rejected": "مرفوض",
}
PUBLIC_METHODS = frozenset({"publisher_transcript", "youtube_caption", "cohere"})
MAX_CHUNK_INDEX = 32667
EMBED_BATCH_SIZE = 32


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso() -> str:
    return _now().isoformat()


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


_WORD_RE = re.compile(r"[A-Za-z\u0600-\u06FF]+")
_SPEAKER_TAG_RE = re.compile(r"\[[^\]]{0,60}\]")
_NON_SPEECH_WORDS = frozenset({
    "موسيقى", "موسيقي", "music", "تصفيق", "applause", "ضحك", "laughter",
    "صمت", "silence", "مؤثرات", "sfx",
})


def transcript_quality_issue(text: str) -> str | None:
    """Return a reason when ASR text is empty, degenerate, or repetitive.

    Cohere occasionally emits only diarization tags or loops the same phrase
    when the downloaded audio has no usable speech (music, noise, or a clip
    whose voice track is missing). Those outputs must never become evidence.
    The thresholds are deliberately conservative so normal short news quotes
    still pass while obvious ASR collapse is rejected.
    """
    cleaned = _SPEAKER_TAG_RE.sub(" ", str(text or ""))
    words = [word.casefold() for word in _WORD_RE.findall(cleaned)]
    if not words:
        return "acquired transcript contains no spoken words"
    meaningful = [word for word in words if word not in _NON_SPEECH_WORDS]
    if len(meaningful) < 3:
        return "acquired transcript contains no usable speech"
    counts = Counter(words)
    top_word, top_count = counts.most_common(1)[0]
    if top_count >= 12 and top_count / len(words) > 0.35:
        return f"acquired transcript is degenerate: '{top_word}' repeated {top_count} times"
    if len(words) >= 20 and len(counts) / len(words) < 0.20:
        return f"acquired transcript has low lexical diversity ({len(counts)} unique words in {len(words)})"
    if len(words) >= 24:
        trigrams = Counter(tuple(words[index:index + 3]) for index in range(len(words) - 2))
        trigram, trigram_count = trigrams.most_common(1)[0]
        if trigram_count >= 8 and trigram_count / (len(words) - 2) > 0.20:
            return "acquired transcript repeats the same phrase excessively"
    return None


_SAFE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def extract_video_id(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("video_id or YouTube URL is required")
    if "://" not in raw and "/" not in raw and "?" not in raw:
        candidate = raw
    else:
        parsed = urlparse(raw if "://" in raw else f"https://{raw}")
        host = (parsed.hostname or "").lower()
        if host in {"youtu.be", "www.youtu.be"}:
            candidate = parsed.path.strip("/").split("/")[0]
        elif parsed.path == "/watch":
            candidate = (parse_qs(parsed.query).get("v") or [""])[0]
        else:
            parts = [part for part in parsed.path.split("/") if part]
            candidate = parts[1] if len(parts) >= 2 and parts[0] in {"embed", "shorts", "live"} else ""
    if not candidate or not _SAFE_VIDEO_ID_RE.fullmatch(candidate):
        raise ValueError("could not extract a valid YouTube video_id from the supplied value")
    return candidate


def _cached_metadata(video_id: str, cache_dir: Path | None = None) -> dict[str, Any] | None:
    try:
        video = get_cached_video(video_id, cache_dir=cache_dir) if cache_dir else get_cached_video(video_id)
    except Exception:
        return None
    return {
        "video_id": video_id,
        "channel_id": video.get("channel_id") or "",
        "channel_title": video.get("channel_title") or "",
        "title": video.get("title") or "",
        "published_at": video.get("published_at") or "",
        "original_url": video.get("original_url") or f"https://www.youtube.com/watch?v={video_id}",
        "metadata_refreshed_at": video.get("metadata_refreshed_at") or "",
        "metadata_source": "cache",
    }


def _db_metadata(video_id: str, db_config: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    try:
        with psycopg2.connect(**dict(db_config or get_db_config()), cursor_factory=RealDictCursor,
                              connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT sd.source_item_id, sd.original_url, sd.title, sd.published_at,
                              sd.language, cs.source_key AS channel_id, cs.display_name AS channel_title
                       FROM source_documents sd
                       LEFT JOIN content_sources cs ON cs.id = sd.content_source_id
                       WHERE sd.source_type='youtube' AND sd.source_item_id=%s""",
                    (video_id,),
                )
                row = cur.fetchone()
    except Exception:
        return None
    if not row:
        return None
    return {
        "video_id": video_id,
        "channel_id": row.get("channel_id") or "",
        "channel_title": row.get("channel_title") or "",
        "title": row.get("title") or "",
        "published_at": str(row.get("published_at") or ""),
        "original_url": row.get("original_url") or f"https://www.youtube.com/watch?v={video_id}",
        "language": row.get("language") or "",
        "metadata_source": "database",
    }


def _network_metadata(video_id: str) -> dict[str, Any] | None:
    try:
        from yt_dlp import YoutubeDL
    except ImportError:
        return None
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        with YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True,
                        "noplaylist": True, "socket_timeout": 30}) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:
        logger.info("YouTube metadata lookup failed for %s: %s", video_id, type(exc).__name__)
        return None
    if not isinstance(info, dict):
        return None
    published = info.get("release_date") or info.get("upload_date")
    if published and len(str(published)) == 8 and str(published).isdigit():
        published = f"{published[0:4]}-{published[4:6]}-{published[6:8]}T00:00:00+00:00"
    elif info.get("timestamp"):
        try:
            published = datetime.fromtimestamp(int(info["timestamp"]), tz=timezone.utc).isoformat()
        except (TypeError, ValueError, OSError):
            published = None
    return {
        "video_id": video_id,
        "channel_id": info.get("channel_id") or "",
        "channel_title": info.get("channel") or info.get("uploader") or "",
        "title": info.get("title") or "",
        "published_at": str(published or ""),
        "original_url": info.get("webpage_url") or url,
        "duration_seconds": info.get("duration"),
        "metadata_source": "yt-dlp",
    }


def resolve_video_metadata(
    video_id_or_url: str,
    *,
    db_config: Mapping[str, Any] | None = None,
    cache_dir: Path | None = None,
    allow_network: bool = True,
    metadata_resolver: Callable[[str], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    video_id = extract_video_id(video_id_or_url)
    if metadata_resolver is not None:
        resolved = dict(metadata_resolver(video_id))
        resolved.setdefault("video_id", video_id)
        resolved.setdefault("original_url", f"https://www.youtube.com/watch?v={video_id}")
        resolved.setdefault("channel_title", resolved.get("channel_name") or "")
        return resolved
    video = _cached_metadata(video_id, cache_dir) or _db_metadata(video_id, db_config)
    if video and video.get("title"):
        return video
    if allow_network:
        network = _network_metadata(video_id)
        if network:
            return network
    if video:
        return video
    raise ValueError(f"no public metadata could be resolved for video_id={video_id!r}")


@dataclass(frozen=True, slots=True)
class AcquisitionAttemptRecord:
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


@dataclass(slots=True)
class AcquisitionResult:
    video_id: str
    status: str
    status_reason: str
    next_action: str
    method: str | None = None
    provider: str = ""
    model: str = ""
    language: str = ""
    provenance: str = ""
    timestamps_available: bool = False
    transcript: Mapping[str, Any] | None = None
    transcript_id: int | None = None
    source_document_id: int | None = None
    article_id: int | None = None
    segment_count: int = 0
    chunks_indexed: int = 0
    embedded_chunks: int = 0
    rag_available: bool = False
    audio_retained: bool = False
    audio_path: str = ""
    attempts: list[AcquisitionAttemptRecord] = field(default_factory=list)
    error: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "status": self.status,
            "status_label_ar": STATUS_LABELS_AR.get(self.status, self.status),
            "status_reason": self.status_reason,
            "next_action": self.next_action,
            "method": self.method,
            "provider": self.provider,
            "model": self.model,
            "language": self.language,
            "provenance": self.provenance,
            "timestamps_available": self.timestamps_available,
            "transcript": dict(self.transcript) if self.transcript else None,
            "transcript_id": self.transcript_id,
            "source_document_id": self.source_document_id,
            "article_id": self.article_id,
            "segment_count": self.segment_count,
            "chunks_indexed": self.chunks_indexed,
            "embedded_chunks": self.embedded_chunks,
            "rag_available": self.rag_available,
            "audio_retained": self.audio_retained,
            "audio_path": self.audio_path,
            "attempts": [attempt.as_dict() for attempt in self.attempts],
            "error": self.error,
            "metadata": dict(self.metadata),
        }


def _attempt(method: str, outcome: str, reason: str, started: str,
             *, provider: str = "", model: str = "", retry_count: int = 0,
             metadata: Mapping[str, Any] | None = None) -> AcquisitionAttemptRecord:
    return AcquisitionAttemptRecord(
        method=method,
        outcome=outcome,
        reason=reason,
        started_at=started,
        finished_at=_now_iso(),
        provider=provider,
        model=model,
        retry_count=retry_count,
        metadata=dict(metadata or {}),
    )


def _cleanup_audio_dir(path: str | Path, allowed_root: str | Path | None = None) -> bool:
    """Delete a temporary audio directory, but only inside a known audio root."""
    if not path:
        return True
    target = Path(path).resolve()
    if allowed_root:
        root = Path(allowed_root).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            logger.warning("Refusing to delete audio outside the configured root: %s", target)
            return False
    if not target.exists():
        return True
    if not target.is_dir():
        logger.warning("Refusing to delete non-directory audio path: %s", target)
        return False
    shutil.rmtree(target, ignore_errors=True)
    return not target.exists()


def _run_provider(provider: Any, video: Mapping[str, Any], attempts: list[AcquisitionAttemptRecord]) -> AcquiredPublicTranscript | None:
    started = _now_iso()
    try:
        transcript = provider.acquire(video)
    except Exception as exc:
        attempts.append(_attempt(
            str(getattr(provider, "method", "unknown")), "failed",
            f"{type(exc).__name__}: {exc}", started,
            provider=str(getattr(provider, "provider", "")),
            metadata={"retryable": bool(getattr(exc, "retryable", False))},
        ))
        return None
    attempts.append(_attempt(
        str(getattr(provider, "method", "unknown")), "succeeded", "transcript_acquired", started,
        provider=str(getattr(provider, "provider", "")),
        metadata={"segments": len(transcript.segments), "language": transcript.language,
                  "provenance": transcript.provenance},
    ))
    return transcript


def _cohere_attempt(
    video: Mapping[str, Any],
    *,
    cohere_config: CohereConfig,
    cohere_client: Any,
    audio_downloader: Any,
    attempts: list[AcquisitionAttemptRecord],
    max_retries: int,
    keep_audio: bool,
) -> tuple[AcquiredPublicTranscript | None, bool, str, str]:
    started = _now_iso()
    audio: AudioBundle | None = None
    try:
        audio = audio_downloader.acquire(video)
    except Exception as exc:
        attempts.append(_attempt(
            "cohere", "failed", f"audio_acquisition_failed: {type(exc).__name__}: {exc}", started,
            provider=str(getattr(audio_downloader, "provider", "yt-dlp+ffmpeg")),
            metadata={"retryable": bool(getattr(exc, "retryable", False)), "stage": "audio"},
        ))
        return None, False, str(exc), ""
    attempts.append(_attempt(
        "cohere", "succeeded", "public_audio_acquired", started,
        provider=str(getattr(audio_downloader, "provider", "yt-dlp+ffmpeg")),
        metadata={
            "audio_dir": str(audio.audio_dir),
            "chunks": len(audio.chunks),
            "duration_seconds": audio.duration_seconds,
        },
    ))
    transcriber = CohereAudioTranscriber(
        cohere_client,
        max_retries=max_retries,
        retry_backoff_seconds=1.0,
    )
    cohere_started = _now_iso()
    audio_dir = str(audio.audio_dir)
    allowed_audio_root = (
        getattr(audio_downloader, "audio_root", None)
        or getattr(audio_downloader, "root", None)
    )

    def _finish(
        acquired: AcquiredPublicTranscript | None,
        retained: bool,
        error_text: str,
        path: str,
    ) -> tuple[AcquiredPublicTranscript | None, bool, str, str]:
        if not keep_audio and path:
            if _cleanup_audio_dir(path, allowed_audio_root):
                retained = False
                path = ""
            else:
                logger.warning("Temporary audio was not deleted: %s", path)
        return acquired, retained, error_text, path

    try:
        combined: CohereCombinedTranscript = transcriber.transcribe_chunks(audio.chunks)
    except CohereTranscriptionError as exc:
        retained = bool(audio and keep_audio)
        attempts.append(_attempt(
            "cohere", "failed", f"{type(exc).__name__}: {exc}", cohere_started,
            provider="cohere", model=cohere_config.model,
            metadata={"retryable": exc.retryable, "stage": "transcription",
                      "audio_dir": audio_dir},
        ))
        return _finish(None, retained, str(exc), audio_dir)
    except Exception as exc:
        attempts.append(_attempt(
            "cohere", "failed", f"{type(exc).__name__}: {exc}", cohere_started,
            provider="cohere", model=cohere_config.model,
            metadata={"retryable": True, "stage": "transcription",
                      "audio_dir": audio_dir},
        ))
        return _finish(None, True, str(exc), audio_dir)
    text = combined.text.strip()
    if not text:
        attempts.append(_attempt(
            "cohere", "failed", "Cohere returned empty transcript text", cohere_started,
            provider="cohere", model=cohere_config.model,
            metadata={"retryable": False, "stage": "transcription"},
        ))
        return _finish(None, True, "Cohere returned empty transcript text", audio_dir)
    attempts.append(_attempt(
        "cohere", "succeeded", "transcript_acquired", cohere_started,
        provider="cohere", model=combined.model,
        retry_count=combined.retries_used,
        metadata={"chunks": combined.chunk_count, "segments": len(combined.segments)},
    ))
    transcript = AcquiredPublicTranscript(
        text=text,
        language=combined.language,
        provenance="asr_from_public_audio",
        segments=combined.segments,
        method="cohere",
        provider="cohere",
        source_url=str(video.get("original_url") or ""),
        model=combined.model,
        timestamps_available=all(segment.get("start_ms") is not None for segment in combined.segments),
        metadata={
            "audio_dir": str(audio.audio_dir),
            "audio_source": str(audio.source_path),
            "chunks": combined.chunk_count,
            "duration_seconds": audio.duration_seconds,
            "transcription_provider": "cohere",
        },
    )
    return _finish(transcript, True, "", audio_dir)


def acquire_public_transcript(
    video: Mapping[str, Any],
    *,
    providers: Sequence[Any] | None = None,
    cohere_config: CohereConfig | None = None,
    cohere_client: Any | None = None,
    audio_downloader: Any | None = None,
    allow_cohere: bool = False,
    allow_local_whisper: bool = False,
    local_whisper_config: Any | None = None,
    local_whisper_model_loader: Callable[..., Any] | None = None,
    audio_permitted: bool | None = None,
    max_retries: int = 2,
    keep_audio: bool = True,
    publisher_fetch: Callable[..., str] | None = None,
    youtube_api_factory: Callable[[], Any] | None = None,
    visible_fetch: Callable[..., str] | None = None,
) -> AcquisitionResult:
    video_id = extract_video_id(str(video.get("video_id") or "").strip())
    attempts: list[AcquisitionAttemptRecord] = []
    if providers is None:
        providers = build_providers(
            publisher_fetch=publisher_fetch,
            youtube_api_factory=youtube_api_factory,
            visible_fetch=visible_fetch,
        )
    acquired: AcquiredPublicTranscript | None = None
    for provider in providers:
        acquired = _run_provider(provider, video, attempts)
        if acquired is not None:
            break

    audio_retained = False
    audio_path = ""
    error = ""
    if acquired is None and allow_cohere and (audio_permitted is not False):
        config = cohere_config or CohereConfig.from_env()
        if not config.enabled:
            attempts.append(_attempt(
                "cohere", "skipped", "cohere_transcription_disabled", _now_iso(),
                provider="cohere", model=config.model,
            ))
            error = "cohere_transcription_disabled"
        elif not config.api_key:
            attempts.append(_attempt(
                "cohere", "skipped", "cohere_api_key_missing", _now_iso(),
                provider="cohere", model=config.model,
            ))
            error = "cohere_api_key_missing"
        else:
            client = cohere_client
            if client is None:
                from src.cohere_audio_transcription import CohereAudioClient
                client = CohereAudioClient(config)
            downloader = audio_downloader or YouTubeAudioDownloader(
                max_duration_seconds=1800,
                max_filesize_mb=100,
            )
            acquired, audio_retained, error, audio_path = _cohere_attempt(
                video,
                cohere_config=config,
                cohere_client=client,
                audio_downloader=downloader,
                attempts=attempts,
                max_retries=max_retries,
                keep_audio=keep_audio,
            )
            if acquired and audio_retained and not audio_path and acquired.metadata.get("audio_dir"):
                audio_path = str(acquired.metadata["audio_dir"])
    elif acquired is None:
        attempts.append(_attempt(
            "cohere", "skipped", "cohere_transcription_disabled", _now_iso(),
            provider="cohere", model=(cohere_config or CohereConfig.from_env()).model,
        ))
        error = "cohere_transcription_disabled"

    if acquired is None and allow_local_whisper:
        # Kept as an ignored compatibility argument for older callers. Public
        # acquisition must follow publisher captions -> YouTube captions ->
        # explicitly approved Cohere audio transcription; Whisper is not a
        # fallback provider for this workflow.
        attempts.append(_attempt(
            "local_whisper", "skipped", "whisper_fallback_not_permitted", _now_iso(),
            provider="local_whisper",
        ))

    if acquired is None:
        retryable = any(
            attempt.outcome == "failed" and bool(attempt.metadata.get("retryable"))
            for attempt in attempts
        )
        reason = error or "no_public_transcript_route_succeeded"
        if not error:
            failed_reasons = [attempt.reason for attempt in attempts if attempt.outcome == "failed"]
            reason = failed_reasons[-1] if failed_reasons else "no_public_transcript_route_succeeded"
        return AcquisitionResult(
            video_id=video_id,
            status="transcription_required" if retryable or error != "rejected" else "rejected",
            status_reason=reason[:1000],
            next_action="retry_audio_transcription" if retryable else "enable_cohere_or_provide_transcript",
            attempts=attempts,
            error=reason[:1000],
            audio_retained=audio_retained,
            audio_path=audio_path,
            metadata={"retryable": retryable},
        )

    text = normalize_transcript_text(acquired.text)
    if not text:
        return AcquisitionResult(
            video_id=video_id,
            status="transcription_required",
            status_reason="acquired transcript text is empty",
            next_action="retry_transcript_acquisition",
            method=acquired.method,
            provider=acquired.provider,
            model=acquired.model,
            attempts=attempts,
            error="acquired transcript text is empty",
        )
    if not (has_arabic(text) or detect_language(text) == "en"):
        return AcquisitionResult(
            video_id=video_id,
            status="rejected",
            status_reason="acquired transcript is neither Arabic nor English",
            next_action="inspect_transcript_language",
            method=acquired.method,
            provider=acquired.provider,
            attempts=attempts,
            error="unsupported transcript language",
        )
    # Validate transcript quality across ALL acquisition methods (captions, publisher, UI, and ASR),
    # and log the real provider method so DB CHECK constraints on youtube_acquisition_attempts never fail.
    issue = transcript_quality_issue(text)
    if issue:
        attempts.append(_attempt(
            acquired.method or "youtube_caption",
            "failed",
            f"quality_rejected: {issue}",
            _now_iso(),
            provider=acquired.provider,
            model=acquired.model,
            metadata={"retryable": False, "stage": "validation"},
        ))
        return AcquisitionResult(
            video_id=video_id,
            status="rejected",
            status_reason=issue,
            next_action="inspect_transcript_quality",
            method=acquired.method,
            provider=acquired.provider,
            model=acquired.model,
            attempts=attempts,
            error=issue,
            audio_retained=audio_retained,
            audio_path=audio_path,
        )
    return AcquisitionResult(
        video_id=video_id,
        status="transcript_available",
        status_reason="transcript_acquired",
        next_action="persist_and_index_transcript",
        method=acquired.method,
        provider=acquired.provider,
        model=acquired.model,
        language=acquired.language,
        provenance=acquired.provenance,
        timestamps_available=bool(acquired.timestamps_available),
        transcript=acquired.as_dict(),
        segment_count=len(acquired.segments),
        audio_retained=audio_retained,
        audio_path=audio_path,
        attempts=attempts,
        metadata=dict(acquired.metadata),
    )


def _transcript_sha256(segments: Sequence[Mapping[str, Any]]) -> str:
    value = "\n".join(
        f"{int(segment.get('sequence', index))}\t"
        f"{segment.get('start_ms') if segment.get('start_ms') is not None else '?'}\t"
        f"{segment.get('end_ms') if segment.get('end_ms') is not None else '?'}\t"
        f"{segment.get('speaker_label') or ''}\t{segment.get('discourse_role') or 'unknown'}\t"
        f"{normalize_transcript_text(str(segment.get('text') or ''))}"
        for index, segment in enumerate(segments)
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _duration_ms(segments: Sequence[Mapping[str, Any]], fallback: Any = None) -> int | None:
    ends = [int(segment["end_ms"]) for segment in segments if segment.get("end_ms") is not None]
    starts = [int(segment["start_ms"]) for segment in segments if segment.get("start_ms") is not None]
    if ends:
        return max(ends)
    if starts:
        return max(starts)
    try:
        if fallback is not None and float(fallback) > 0:
            return int(float(fallback) * 1000)
    except (TypeError, ValueError):
        pass
    return None


def _upsert_content_source(cur, video: Mapping[str, Any]) -> int:
    channel_id = str(video.get("channel_id") or "").strip()
    channel_name = str(video.get("channel_title") or video.get("channel_name") or "").strip()
    source_key = channel_id or channel_name.casefold() or "youtube-unknown"
    display_name = channel_name or "YouTube"
    cur.execute(
        """INSERT INTO content_sources (source_type, source_key, display_name)
           VALUES ('youtube', %s, %s)
           ON CONFLICT (source_type, source_key) DO UPDATE SET
             display_name = COALESCE(NULLIF(BTRIM(EXCLUDED.display_name), ''), content_sources.display_name)
           RETURNING id""",
        (source_key, display_name),
    )
    return int(cur.fetchone()["id"])


def _upsert_source_document(cur, video: Mapping[str, Any], content_source_id: int) -> int:
    video_id = str(video["video_id"])
    original_url = str(video.get("original_url") or f"https://www.youtube.com/watch?v={video_id}")
    title = str(video.get("title") or video_id)
    published_at = _parse_iso(str(video.get("published_at") or ""))
    language = str(video.get("language") or "ar")
    cur.execute(
        """INSERT INTO source_documents
             (content_source_id, source_type, source_item_id, original_url, title,
              published_at, language, processing_status, metadata_refreshed_at)
           VALUES (%s, 'youtube', %s, %s, %s, %s, %s, 'transcript_ready', NOW())
           ON CONFLICT (source_type, source_item_id) DO UPDATE SET
             original_url = EXCLUDED.original_url,
             title = COALESCE(NULLIF(BTRIM(EXCLUDED.title), ''), source_documents.title),
             published_at = COALESCE(EXCLUDED.published_at, source_documents.published_at),
             language = COALESCE(NULLIF(BTRIM(EXCLUDED.language), ''), source_documents.language),
             processing_status = CASE
               WHEN source_documents.processing_status = 'indexed' THEN 'indexed'
               ELSE 'transcript_ready'
             END,
             updated_at = NOW()
           RETURNING id""",
        (content_source_id, video_id, original_url, title, published_at, language),
    )
    return int(cur.fetchone()["id"])


def _upsert_article_anchor(cur, video: Mapping[str, Any], source_document_id: int) -> int:
    video_id = str(video["video_id"])
    original_url = str(video.get("original_url") or f"https://www.youtube.com/watch?v={video_id}")
    title = str(video.get("title") or video_id)
    channel_name = str(video.get("channel_title") or video.get("channel_name") or "YouTube")
    published_at = _parse_iso(str(video.get("published_at") or ""))
    cur.execute(
        """INSERT INTO analyzed_articles
             (canonical_url, source_name, title, published_at, category, tone,
              summary_generated, analysis_status, source_document_id)
           VALUES (%s, %s, %s, %s, 'youtube', NULL, '', 'completed', %s)
           ON CONFLICT (canonical_url) DO NOTHING""",
        (original_url, channel_name, title, published_at, source_document_id),
    )
    cur.execute("SELECT id, source_document_id FROM analyzed_articles WHERE canonical_url=%s FOR UPDATE",
                (original_url,))
    row = cur.fetchone()
    if not row:
        raise RuntimeError("could not create or find the Gold article anchor")
    article_id, existing_source = int(row["id"]), row["source_document_id"]
    if existing_source is None:
        cur.execute("UPDATE analyzed_articles SET source_document_id=%s, updated_at=NOW() WHERE id=%s",
                    (source_document_id, article_id))
    elif int(existing_source) != int(source_document_id):
        raise ValueError("video URL belongs to a different Gold document; refusing to modify it")
    return article_id


def _upsert_acquisition_row(
    cur,
    video: Mapping[str, Any],
    *,
    status: str,
    status_reason: str,
    next_action: str,
    method: str | None = None,
    provider: str = "",
    model: str = "",
    language: str = "",
    provenance: str = "",
    transcript_id: int | None = None,
    transcript_sha256: str = "",
    segment_count: int = 0,
    duration_ms: int | None = None,
    timestamps_available: bool = False,
    indexed: bool = False,
    audio_retained: bool = False,
    audio_path: str = "",
    error: str = "",
    attempts: Sequence[AcquisitionAttemptRecord] = (),
    metadata: Mapping[str, Any] | None = None,
) -> None:
    video_id = str(video["video_id"])
    published_at = _parse_iso(str(video.get("published_at") or ""))
    original_url = str(video.get("original_url") or f"https://www.youtube.com/watch?v={video_id}")
    channel_name = str(video.get("channel_title") or video.get("channel_name") or "")
    channel_id = str(video.get("channel_id") or "")
    caption_language = str((metadata or {}).get("caption_language") or language or "")
    caption_kind = str((metadata or {}).get("caption_kind") or "")
    publisher_ok = method == "publisher_transcript"
    youtube_ok = method == "youtube_caption"
    attempts_payload = [attempt.as_dict() for attempt in attempts]
    cur.execute(
        """INSERT INTO youtube_video_acquisitions (
             video_id, channel_id, channel_name, title, published_at, video_url,
             publisher_transcript_available, youtube_caption_available, caption_language, caption_kind,
             transcript_acquired, transcript_id, transcript_provenance, transcript_has_timestamps,
             transcript_indexed, rag_indexed, media_available, media_authorized, media_source_note,
             processing_provider, processing_job_approved, processing_service_approved,
             status, status_reason, next_action, availability_checked,
             acquisition_method, provider, model, language, transcript_sha256,
             transcript_segment_count, transcript_duration_ms, audio_retained, audio_path,
             last_error, attempts, metadata, last_assessed_at, updated_at
           ) VALUES (
             %s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
             %s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,NOW(),NOW()
           )
           ON CONFLICT (video_id) DO UPDATE SET
             channel_id=EXCLUDED.channel_id,
             channel_name=EXCLUDED.channel_name,
             title=EXCLUDED.title,
             published_at=COALESCE(EXCLUDED.published_at, youtube_video_acquisitions.published_at),
             video_url=EXCLUDED.video_url,
             publisher_transcript_available=EXCLUDED.publisher_transcript_available,
             youtube_caption_available=EXCLUDED.youtube_caption_available,
             caption_language=EXCLUDED.caption_language,
             caption_kind=EXCLUDED.caption_kind,
             transcript_acquired=EXCLUDED.transcript_acquired,
             transcript_id=COALESCE(EXCLUDED.transcript_id, youtube_video_acquisitions.transcript_id),
             transcript_provenance=COALESCE(NULLIF(EXCLUDED.transcript_provenance,''), youtube_video_acquisitions.transcript_provenance),
             transcript_has_timestamps=EXCLUDED.transcript_has_timestamps,
             transcript_indexed=EXCLUDED.transcript_indexed,
             rag_indexed=EXCLUDED.rag_indexed,
             media_available=EXCLUDED.media_available,
             media_authorized=EXCLUDED.media_authorized,
             media_source_note=EXCLUDED.media_source_note,
             processing_provider=EXCLUDED.processing_provider,
             processing_job_approved=EXCLUDED.processing_job_approved,
             processing_service_approved=EXCLUDED.processing_service_approved,
             status=EXCLUDED.status,
             status_reason=EXCLUDED.status_reason,
             next_action=EXCLUDED.next_action,
             availability_checked=EXCLUDED.availability_checked,
             acquisition_method=COALESCE(EXCLUDED.acquisition_method, youtube_video_acquisitions.acquisition_method),
             provider=COALESCE(NULLIF(EXCLUDED.provider,''), youtube_video_acquisitions.provider),
             model=COALESCE(NULLIF(EXCLUDED.model,''), youtube_video_acquisitions.model),
             language=COALESCE(NULLIF(EXCLUDED.language,''), youtube_video_acquisitions.language),
             transcript_sha256=COALESCE(NULLIF(EXCLUDED.transcript_sha256,''), youtube_video_acquisitions.transcript_sha256),
             transcript_segment_count=EXCLUDED.transcript_segment_count,
             transcript_duration_ms=EXCLUDED.transcript_duration_ms,
             audio_retained=EXCLUDED.audio_retained,
             audio_path=COALESCE(NULLIF(EXCLUDED.audio_path,''), youtube_video_acquisitions.audio_path),
             last_error=EXCLUDED.last_error,
             attempts=EXCLUDED.attempts,
             metadata=EXCLUDED.metadata,
             last_assessed_at=NOW(),
             updated_at=NOW()""",
        (
            video_id, channel_id, channel_name, str(video.get("title") or video_id),
            published_at, original_url,
            publisher_ok, youtube_ok, caption_language, caption_kind,
            transcript_id is not None, transcript_id, provenance, timestamps_available,
            indexed, indexed, audio_retained, False, "public_audio" if audio_retained else "",
            "cohere" if method == "cohere" else "", False, False,
            status, status_reason[:1000], next_action, True,
            method, provider, model, language, transcript_sha256,
            segment_count, duration_ms, audio_retained, audio_path,
            error[:1000], Json(attempts_payload), Json(dict(metadata or {})),
        ),
    )
    for attempt in attempts:
        cur.execute(
            """INSERT INTO youtube_acquisition_attempts
                 (video_id, method, outcome, reason, started_at, finished_at, provider, model,
                  retry_count, metadata)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            (video_id, attempt.method, attempt.outcome, attempt.reason[:1000],
             _parse_iso(attempt.started_at), _parse_iso(attempt.finished_at),
             attempt.provider, attempt.model, attempt.retry_count, Json(dict(attempt.metadata))),
        )


def _embed_chunks(chunks: Sequence[Mapping[str, Any]], embedder: Any | None) -> list[list[float] | None]:
    if not chunks:
        return []
    if embedder is None:
        try:
            from src.rag_engine import embed_texts_ollama
            embedder = embed_texts_ollama
        except Exception:
            return [None] * len(chunks)
    vectors: list[list[float] | None] = []
    texts = [str(chunk["chunk_text"]) for chunk in chunks]
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        try:
            batch_vectors = embedder(batch)
        except Exception:
            logger.warning("Embedding public transcript chunks failed; storing text for lexical retrieval",
                           exc_info=True)
            vectors.extend([None] * len(batch))
            continue
        if len(batch_vectors) != len(batch):
            vectors.extend([None] * len(batch))
            continue
        for vector in batch_vectors:
            vectors.append(list(vector) if vector else None)
    return vectors


def persist_public_transcript(
    video: Mapping[str, Any],
    transcript: Mapping[str, Any] | AcquiredPublicTranscript,
    *,
    db_config: Mapping[str, Any] | None = None,
    embedder: Any | None = None,
    mark_indexed: bool = True,
    attempts: Sequence[AcquisitionAttemptRecord] = (),
    audio_retained: bool = False,
    audio_path: str = "",
    status_reason: str = "public_transcript_indexed",
) -> dict[str, Any]:
    if isinstance(transcript, AcquiredPublicTranscript):
        payload = transcript.as_dict()
    else:
        payload = dict(transcript)
    video_id = str(video.get("video_id") or "").strip()
    if not video_id:
        raise ValueError("video_id is required")
    provenance = str(payload.get("provenance") or "").strip()
    if provenance not in PUBLIC_PROVENANCE:
        raise ValueError("public transcript provenance is invalid")
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, Sequence) or isinstance(raw_segments, (str, bytes)) or not raw_segments:
        raise ValueError("public transcript requires at least one segment")
    segments: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_segments):
        if not isinstance(raw, Mapping):
            raise ValueError(f"transcript segment {index} must be an object")
        text = normalize_transcript_text(str(raw.get("text") or ""))
        if not text:
            continue
        start_ms = raw.get("start_ms")
        end_ms = raw.get("end_ms")
        if start_ms is not None and (not isinstance(start_ms, int) or isinstance(start_ms, bool) or start_ms < 0):
            raise ValueError(f"transcript segment {index} has an invalid start_ms")
        if end_ms is not None and (not isinstance(end_ms, int) or isinstance(end_ms, bool) or end_ms < 0):
            raise ValueError(f"transcript segment {index} has an invalid end_ms")
        if start_ms is None and end_ms is not None:
            raise ValueError(f"transcript segment {index} cannot set end_ms without start_ms")
        if start_ms is not None and end_ms is not None and end_ms < start_ms:
            raise ValueError(f"transcript segment {index} ends before it starts")
        if index > MAX_CHUNK_INDEX - 100:
            raise ValueError("transcript has too many segments for the RAG chunk-index range")
        segments.append({
            "sequence": index,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "text": text,
            "speaker_label": raw.get("speaker_label"),
            "discourse_role": str(raw.get("discourse_role") or "unknown"),
        })
    if not segments:
        raise ValueError("public transcript contains no non-empty segments")
    timed_flags = [segment["start_ms"] is not None for segment in segments]
    if any(timed_flags) and not all(timed_flags):
        raise ValueError("transcript segments must be uniformly timed or uniformly untimed")
    timestamps_available = all(timed_flags)
    text = "\n".join(segment["text"] for segment in segments)
    if not text.strip():
        raise ValueError("public transcript text is empty")
    issue = transcript_quality_issue(text)
    if issue:
        raise ValueError(issue)
    language = str(payload.get("language") or detect_language(text))
    duration = _duration_ms(segments, payload.get("duration_seconds"))
    transcript_hash = _transcript_sha256(segments)

    conn = psycopg2.connect(**dict(db_config or get_db_config()), cursor_factory=RealDictCursor,
                            connect_timeout=10)
    try:
        conn.set_client_encoding("UTF8")
        with conn.cursor() as cur:
            content_source_id = _upsert_content_source(cur, video)
            source_document_id = _upsert_source_document(cur, video, content_source_id)
            cur.execute("SELECT id FROM source_documents WHERE id=%s FOR UPDATE", (source_document_id,))
            cur.execute(
                """SELECT id FROM document_transcripts
                   WHERE source_document_id=%s AND transcript_sha256=%s
                   ORDER BY created_at DESC, id DESC LIMIT 1""",
                (source_document_id, transcript_hash),
            )
            existing = cur.fetchone()
            if existing:
                transcript_id = int(existing["id"])
                cur.execute(
                    """UPDATE document_transcripts SET
                         provenance=%s, language=%s, timestamps_available=%s,
                         acquisition_method=%s, provider=%s, model=%s, source_url=%s,
                         duration_ms=%s, acquisition_metadata=%s
                       WHERE id=%s""",
                    (provenance, language, timestamps_available,
                     str(payload.get("method") or ""), str(payload.get("provider") or ""),
                     str(payload.get("model") or ""), str(payload.get("source_url") or ""),
                     duration, Json(dict(payload.get("metadata") or {})), transcript_id),
                )
            else:
                cur.execute(
                    """INSERT INTO document_transcripts
                         (source_document_id, permission_id, provenance, language, transcript_sha256,
                          timestamps_available, acquisition_method, provider, model, source_url,
                          duration_ms, acquisition_metadata, is_active)
                       VALUES (%s, NULL, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, FALSE)
                       RETURNING id""",
                    (source_document_id, provenance, language, transcript_hash,
                     timestamps_available, str(payload.get("method") or ""),
                     str(payload.get("provider") or ""), str(payload.get("model") or ""),
                     str(payload.get("source_url") or ""), duration,
                     Json(dict(payload.get("metadata") or {}))),
                )
                transcript_id = int(cur.fetchone()["id"])
            cur.execute("UPDATE document_transcripts SET is_active=FALSE WHERE source_document_id=%s AND id<>%s",
                        (source_document_id, transcript_id))
            cur.execute("UPDATE document_transcripts SET is_active=TRUE WHERE id=%s", (transcript_id,))
            for segment in segments:
                cur.execute(
                    """INSERT INTO document_transcript_segments
                         (transcript_id, sequence, start_ms, end_ms, speaker_label, discourse_role, segment_text)
                       VALUES (%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (transcript_id, sequence) DO UPDATE SET
                         start_ms=EXCLUDED.start_ms, end_ms=EXCLUDED.end_ms,
                         speaker_label=EXCLUDED.speaker_label,
                         discourse_role=EXCLUDED.discourse_role,
                         segment_text=EXCLUDED.segment_text""",
                    (transcript_id, segment["sequence"], segment["start_ms"], segment["end_ms"],
                     segment["speaker_label"], segment["discourse_role"], segment["text"]),
                )
            article_id = _upsert_article_anchor(cur, video, source_document_id)
            segment_rows = [{
                "sequence": segment["sequence"], "start_ms": segment["start_ms"],
                "end_ms": segment["end_ms"], "discourse_role": segment["discourse_role"],
                "speaker_label": segment["speaker_label"], "segment_text": segment["text"],
            } for segment in segments]
            chunks = build_transcript_chunks(
                article_id,
                str(video.get("channel_title") or video.get("channel_name") or "YouTube"),
                _parse_iso(str(video.get("published_at") or "")),
                transcript_id,
                segment_rows,
            )
            vectors = _embed_chunks(chunks, embedder)
            cur.execute(
                "UPDATE article_chunks SET is_active=FALSE WHERE article_id=%s AND transcript_id IS NOT NULL",
                (article_id,),
            )
            for chunk, vector in zip(chunks, vectors):
                cur.execute(
                    """INSERT INTO article_chunks
                         (article_id, chunk_index, chunk_type, chunk_text, governorate, category,
                          source_name, published_at, embedding, transcript_id, evidence_start_ms,
                          evidence_end_ms, discourse_role, is_active, updated_at)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,TRUE,NOW())
                       ON CONFLICT (article_id, chunk_index) DO UPDATE SET
                         chunk_type=EXCLUDED.chunk_type, chunk_text=EXCLUDED.chunk_text,
                         governorate=EXCLUDED.governorate, category=EXCLUDED.category,
                         source_name=EXCLUDED.source_name, published_at=EXCLUDED.published_at,
                         embedding=EXCLUDED.embedding, transcript_id=EXCLUDED.transcript_id,
                         evidence_start_ms=EXCLUDED.evidence_start_ms,
                         evidence_end_ms=EXCLUDED.evidence_end_ms,
                         discourse_role=EXCLUDED.discourse_role, is_active=TRUE, updated_at=NOW()""",
                    (chunk["article_id"], chunk["chunk_index"], chunk["chunk_type"], chunk["chunk_text"],
                     chunk["governorate"], chunk["category"], chunk["source_name"], chunk["published_at"],
                     vector, chunk["transcript_id"], chunk["evidence_start_ms"], chunk["evidence_end_ms"],
                     chunk["discourse_role"]),
                )
            indexed = bool(mark_indexed)
            if indexed:
                cur.execute(
                    "UPDATE source_documents SET processing_status='indexed', updated_at=NOW() WHERE id=%s",
                    (source_document_id,),
                )
            _upsert_acquisition_row(
                cur, video,
                status="indexed" if indexed else "transcript_available",
                status_reason=status_reason,
                next_action="none" if indexed else "index_transcript_chunks",
                method=str(payload.get("method") or ""),
                provider=str(payload.get("provider") or ""),
                model=str(payload.get("model") or ""),
                language=language,
                provenance=provenance,
                transcript_id=transcript_id,
                transcript_sha256=transcript_hash,
                segment_count=len(segments),
                duration_ms=duration,
                timestamps_available=timestamps_available,
                indexed=indexed,
                audio_retained=audio_retained,
                audio_path=audio_path,
                attempts=attempts,
                metadata=payload.get("metadata") or {},
            )
        conn.commit()
        embedded = sum(1 for vector in vectors if vector)
        return {
            "source_document_id": source_document_id,
            "transcript_id": transcript_id,
            "article_id": article_id,
            "segment_count": len(segments),
            "chunks_indexed": len(chunks),
            "embedded_chunks": embedded,
            "timestamps_available": timestamps_available,
            "language": language,
            "provenance": provenance,
            "duration_ms": duration,
            "transcript_sha256": transcript_hash,
            "rag_available": indexed and bool(chunks),
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def record_acquisition_failure(
    video: Mapping[str, Any],
    *,
    status: str,
    status_reason: str,
    next_action: str,
    attempts: Sequence[AcquisitionAttemptRecord] = (),
    method: str | None = None,
    provider: str = "",
    model: str = "",
    error: str = "",
    audio_retained: bool = False,
    audio_path: str = "",
    db_config: Mapping[str, Any] | None = None,
) -> None:
    if status not in STATUS_LABELS_AR:
        status = "transcription_required"
    try:
        conn = psycopg2.connect(**dict(db_config or get_db_config()), cursor_factory=RealDictCursor,
                                connect_timeout=10)
        try:
            conn.set_client_encoding("UTF8")
            with conn.cursor() as cur:
                content_source_id = _upsert_content_source(cur, video)
                _upsert_source_document(cur, video, content_source_id)
                _upsert_acquisition_row(
                    cur, video,
                    status=status,
                    status_reason=status_reason,
                    next_action=next_action,
                    method=method,
                    provider=provider,
                    model=model,
                    error=error,
                    audio_retained=audio_retained,
                    audio_path=audio_path,
                    attempts=attempts,
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    except Exception:
        logger.exception("Could not record acquisition failure for video_id=%s", video.get("video_id"))


def run_public_acquisition(
    video_id_or_url: str,
    *,
    db_config: Mapping[str, Any] | None = None,
    cache_dir: Path | None = None,
    allow_network: bool = True,
    metadata_resolver: Callable[[str], Mapping[str, Any]] | None = None,
    providers: Sequence[Any] | None = None,
    cohere_config: CohereConfig | None = None,
    cohere_client: Any | None = None,
    audio_downloader: Any | None = None,
    allow_cohere: bool = False,
    allow_local_whisper: bool = False,
    local_whisper_config: Any | None = None,
    local_whisper_model_loader: Callable[..., Any] | None = None,
    audio_permitted: bool | None = None,
    embedder: Any | None = None,
    persist: bool = True,
    max_retries: int = 2,
    keep_audio: bool = False,
    reuse_existing: bool = True,
) -> dict[str, Any]:
    resolved_video_id = extract_video_id(video_id_or_url)
    if reuse_existing and persist:
        existing = find_active_indexed_transcript(resolved_video_id, db_config=db_config)
        if existing is not None:
            return existing
    video = resolve_video_metadata(
        video_id_or_url, db_config=db_config, cache_dir=cache_dir,
        allow_network=allow_network, metadata_resolver=metadata_resolver,
    )
    acquired = acquire_public_transcript(
        video,
        providers=providers,
        cohere_config=cohere_config,
        cohere_client=cohere_client,
        audio_downloader=audio_downloader,
        allow_cohere=allow_cohere,
        allow_local_whisper=allow_local_whisper,
        local_whisper_config=local_whisper_config,
        local_whisper_model_loader=local_whisper_model_loader,
        audio_permitted=audio_permitted,
        max_retries=max_retries,
        keep_audio=keep_audio,
    )
    if acquired.transcript is None:
        if persist:
            record_acquisition_failure(
                video,
                status=acquired.status,
                status_reason=acquired.status_reason,
                next_action=acquired.next_action,
                attempts=acquired.attempts,
                method=acquired.method,
                provider=acquired.provider,
                model=acquired.model,
                error=acquired.error,
                audio_retained=acquired.audio_retained,
                audio_path=acquired.audio_path,
                db_config=db_config,
            )
        return acquired.as_dict()
    if not persist:
        return acquired.as_dict()
    try:
        stored = persist_public_transcript(
            video,
            acquired.transcript,
            db_config=db_config,
            embedder=embedder,
            mark_indexed=True,
            attempts=acquired.attempts,
            audio_retained=acquired.audio_retained,
            audio_path=acquired.audio_path,
        )
    except Exception as exc:
        logger.exception("Public transcript persistence failed for video_id=%s", video.get("video_id"))
        acquired.status = "rejected"
        acquired.status_reason = f"transcript_persistence_failed: {type(exc).__name__}: {exc}"
        acquired.next_action = "inspect_persistence_error"
        acquired.error = acquired.status_reason
        if persist:
            record_acquisition_failure(
                video,
                status="rejected",
                status_reason=acquired.status_reason,
                next_action=acquired.next_action,
                attempts=acquired.attempts,
                method=acquired.method,
                provider=acquired.provider,
                model=acquired.model,
                error=acquired.error,
                audio_retained=acquired.audio_retained,
                audio_path=acquired.audio_path,
                db_config=db_config,
            )
        return acquired.as_dict()
    acquired.status = "indexed"
    acquired.status_reason = "public_transcript_indexed"
    acquired.next_action = "none"
    acquired.transcript_id = stored["transcript_id"]
    acquired.source_document_id = stored["source_document_id"]
    acquired.article_id = stored["article_id"]
    acquired.segment_count = stored["segment_count"]
    acquired.chunks_indexed = stored["chunks_indexed"]
    acquired.embedded_chunks = stored["embedded_chunks"]
    acquired.rag_available = stored["rag_available"]
    acquired.language = stored["language"]
    acquired.provenance = stored["provenance"]
    acquired.timestamps_available = stored["timestamps_available"]
    acquired.metadata = {**dict(acquired.metadata), **stored}
    return acquired.as_dict()


def get_transcript_inspection(video_id: str, *, db_config: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    with psycopg2.connect(**dict(db_config or get_db_config()), cursor_factory=RealDictCursor,
                          connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT sd.id AS source_document_id, sd.source_item_id, sd.original_url,
                          sd.title, sd.published_at, sd.language, sd.processing_status,
                          aa.id AS article_id,
                          dt.id AS transcript_id, dt.provenance, dt.language AS transcript_language,
                          dt.timestamps_available, dt.is_active, dt.acquisition_method,
                          dt.provider, dt.model, dt.source_url, dt.duration_ms, dt.created_at,
                          (SELECT COUNT(*) FROM document_transcript_segments s
                           WHERE s.transcript_id=dt.id) AS segment_count,
                          (SELECT COUNT(*) FROM article_chunks ac
                           WHERE ac.transcript_id=dt.id AND ac.is_active) AS active_chunk_count,
                          (SELECT COUNT(*) FROM article_chunks ac
                           WHERE ac.transcript_id=dt.id AND ac.is_active AND ac.embedding IS NOT NULL) AS embedded_chunk_count
                   FROM source_documents sd
                   LEFT JOIN analyzed_articles aa ON aa.source_document_id=sd.id
                   LEFT JOIN document_transcripts dt
                     ON dt.source_document_id=sd.id AND dt.is_active
                   WHERE sd.source_type='youtube' AND sd.source_item_id=%s
                   ORDER BY dt.created_at DESC NULLS LAST
                   LIMIT 1""",
                (video_id,),
            )
            row = cur.fetchone()
            if not row:
                return None
            result = dict(row)
            if result.get("transcript_id"):
                cur.execute(
                    """SELECT sequence, start_ms, end_ms, speaker_label, discourse_role, segment_text
                       FROM document_transcript_segments WHERE transcript_id=%s ORDER BY sequence""",
                    (result["transcript_id"],),
                )
                result["segments"] = [dict(segment) for segment in cur.fetchall()]
            else:
                result["segments"] = []
            cur.execute("SELECT * FROM youtube_video_acquisitions WHERE video_id=%s", (video_id,))
            acquisition = cur.fetchone()
            result["acquisition"] = dict(acquisition) if acquisition else None
            result["rag_available"] = bool(
                result.get("transcript_id") and int(result.get("active_chunk_count") or 0) > 0
            )
            return result


def retry_state_from_acquisition(
    status: str | None,
    attempts: Sequence[Mapping[str, Any]] | str | None = (),
    last_assessed_at: Any = None,
    *,
    rag_available: bool = False,
    cooldown_hours: float = 24.0,
    backoff_hours: float = 24.0,
    max_backoff_hours: float = 168.0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Derive a bounded retry decision from the existing acquisition audit.

    No new column is required: the acquisition row stores ``status`` and
    ``last_assessed_at``, and every attempt is already recorded in
    ``youtube_acquisition_attempts`` / the row's ``attempts`` JSON.
    """
    if isinstance(attempts, str):
        try:
            attempts = json.loads(attempts)
        except (TypeError, ValueError):
            attempts = []
    attempt_list = [dict(item) for item in (attempts or []) if isinstance(item, Mapping)]
    current = now or _now()

    if status in {"indexed", "ready_for_rag"} and rag_available:
        return {
            "allowed": False,
            "reason": "already_indexed",
            "attempts": len(attempt_list),
            "next_retry_at": None,
        }

    if status not in {
        "transcription_required",
        "awaiting_media_permission",
        "awaiting_processing_approval",
        "awaiting_usage_review",
        "rejected",
    }:
        return {
            "allowed": True,
            "reason": "not_in_cooldown",
            "attempts": len(attempt_list),
            "next_retry_at": None,
        }

    last_attempt = _parse_iso(str(last_assessed_at)) if last_assessed_at else None
    if last_attempt is None:
        attempt_dates = [
            parsed for parsed in (
                _parse_iso(str(attempt.get("finished_at") or attempt.get("started_at") or attempt.get("created_at") or ""))
                for attempt in attempt_list
            )
            if parsed is not None
        ]
        last_attempt = max(attempt_dates) if attempt_dates else None
    if last_attempt is None:
        return {
            "allowed": True,
            "reason": "no_prior_attempt",
            "attempts": len(attempt_list),
            "next_retry_at": None,
        }

    attempt_count = len(attempt_list)
    if attempt_count:
        backoff = min(backoff_hours * (2 ** max(0, attempt_count - 1)), max_backoff_hours)
    else:
        backoff = min(cooldown_hours, max_backoff_hours)
    next_retry = last_attempt + timedelta(hours=backoff)
    allowed = current >= next_retry
    return {
        "allowed": allowed,
        "reason": "cooldown_elapsed" if allowed else "cooldown",
        "attempts": attempt_count,
        "last_attempt_at": last_attempt.isoformat(),
        "next_retry_at": next_retry.isoformat(),
        "backoff_hours": backoff,
    }


def find_active_indexed_transcript(
    video_id: str,
    *,
    db_config: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the existing active, embedded transcript for a video, if any.

    This is the reuse-before-network check. It never calls a provider.
    """
    try:
        inspection = get_transcript_inspection(video_id, db_config=db_config)
    except Exception:
        logger.info("Could not inspect existing transcript for video_id=%s", video_id, exc_info=True)
        return None
    if not inspection or not inspection.get("rag_available"):
        return None
    acquisition = inspection.get("acquisition") or {}
    return {
        "video_id": video_id,
        "status": "indexed",
        "status_reason": "reused_active_transcript",
        "next_action": "none",
        "reused": True,
        "transcript_id": inspection.get("transcript_id"),
        "source_document_id": inspection.get("source_document_id"),
        "article_id": inspection.get("article_id"),
        "segment_count": inspection.get("segment_count") or 0,
        "chunks_indexed": inspection.get("active_chunk_count") or 0,
        "embedded_chunks": inspection.get("embedded_chunk_count") or 0,
        "rag_available": True,
        "language": inspection.get("transcript_language") or inspection.get("language") or "",
        "provenance": inspection.get("provenance") or "",
        "timestamps_available": bool(inspection.get("timestamps_available")),
        "method": inspection.get("acquisition_method") or acquisition.get("method") or "",
        "provider": inspection.get("provider") or acquisition.get("provider") or "",
        "model": inspection.get("model") or acquisition.get("model") or "",
        "duration_ms": inspection.get("duration_ms"),
        "audio_retained": bool(acquisition.get("audio_retained")),
        "audio_path": acquisition.get("audio_path"),
        "acquisition": inspection.get("acquisition"),
        "attempts": acquisition.get("attempts") or [],
        "error": "",
    }


def get_video_knowledge_states(
    video_ids: Sequence[str],
    *,
    db_config: Mapping[str, Any] | None = None,
    cooldown_hours: float = 24.0,
    backoff_hours: float = 24.0,
    max_backoff_hours: float = 168.0,
    now: datetime | None = None,
) -> dict[str, dict[str, Any]]:
    """Return transcript/acquisition state for many videos in one connection."""
    ids = [str(video_id) for video_id in video_ids if video_id]
    states: dict[str, dict[str, Any]] = {
        video_id: {
            "video_id": video_id,
            "already_indexed": False,
            "rag_available": False,
            "transcript_id": None,
            "source_document_id": None,
            "article_id": None,
            "acquisition_status": None,
            "attempts": [],
            "last_assessed_at": None,
            "retry": {
                "allowed": True,
                "reason": "unknown",
                "attempts": 0,
                "next_retry_at": None,
            },
        }
        for video_id in ids
    }
    if not ids:
        return states
    try:
        with psycopg2.connect(**dict(db_config or get_db_config()), cursor_factory=RealDictCursor,
                              connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT video_id, status, attempts, last_assessed_at
                       FROM youtube_video_acquisitions WHERE video_id = ANY(%s)""",
                    (ids,),
                )
                acquisitions = {str(row["video_id"]): dict(row) for row in cur.fetchall()}
                cur.execute(
                    """SELECT sd.source_item_id AS video_id, sd.id AS source_document_id,
                              aa.id AS article_id, dt.id AS transcript_id,
                              dt.provenance, dt.language, dt.timestamps_available,
                              (SELECT COUNT(*) FROM article_chunks ac
                               WHERE ac.transcript_id=dt.id AND ac.is_active) AS active_chunk_count,
                              (SELECT COUNT(*) FROM article_chunks ac
                               WHERE ac.transcript_id=dt.id AND ac.is_active
                                 AND ac.embedding IS NOT NULL) AS embedded_chunk_count,
                              (SELECT COUNT(*) FROM document_transcript_segments s
                               WHERE s.transcript_id=dt.id) AS segment_count
                       FROM source_documents sd
                       LEFT JOIN analyzed_articles aa ON aa.source_document_id=sd.id
                       JOIN document_transcripts dt
                         ON dt.source_document_id=sd.id AND dt.is_active
                       WHERE sd.source_type='youtube' AND sd.source_item_id = ANY(%s)
                       ORDER BY dt.created_at DESC""",
                    (ids,),
                )
                transcripts: dict[str, dict[str, Any]] = {}
                for row in cur.fetchall():
                    video_id = str(row["video_id"])
                    transcripts.setdefault(video_id, dict(row))
    except Exception:
        logger.exception("Could not read video knowledge state")
        return states

    for video_id, state in states.items():
        transcript = transcripts.get(video_id)
        acquisition = acquisitions.get(video_id) or {}
        active_chunks = int((transcript or {}).get("active_chunk_count") or 0)
        state.update({
            "already_indexed": bool(transcript and active_chunks > 0),
            "rag_available": bool(transcript and active_chunks > 0),
            "transcript_id": (transcript or {}).get("transcript_id"),
            "source_document_id": (transcript or {}).get("source_document_id"),
            "article_id": (transcript or {}).get("article_id"),
            "provenance": (transcript or {}).get("provenance"),
            "language": (transcript or {}).get("language"),
            "timestamps_available": bool((transcript or {}).get("timestamps_available")),
            "active_chunk_count": active_chunks,
            "embedded_chunk_count": int((transcript or {}).get("embedded_chunk_count") or 0),
            "segment_count": int((transcript or {}).get("segment_count") or 0),
            "acquisition_status": acquisition.get("status"),
            "attempts": acquisition.get("attempts") or [],
            "last_assessed_at": acquisition.get("last_assessed_at"),
        })
        state["retry"] = retry_state_from_acquisition(
            acquisition.get("status"),
            acquisition.get("attempts") or [],
            acquisition.get("last_assessed_at"),
            rag_available=state["rag_available"],
            cooldown_hours=cooldown_hours,
            backoff_hours=backoff_hours,
            max_backoff_hours=max_backoff_hours,
            now=now,
        )
    return states


def get_acquisition_status(video_id: str, *, db_config: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    with psycopg2.connect(**dict(db_config or get_db_config()), cursor_factory=RealDictCursor,
                          connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM youtube_video_acquisitions WHERE video_id=%s", (video_id,))
            row = cur.fetchone()
            return dict(row) if row else None
