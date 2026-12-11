"""Public transcript providers for publisher pages, YouTube, and audio.

Priority is intentionally fixed:

1. publisher-provided public transcript
2. YouTube caption/transcript API (manual before automatic)
3. YouTube visible "Show transcript" data on the public watch page
4. publicly accessible audio downloaded with yt-dlp and transcribed by Cohere

No provider bypasses login, DRM, CAPTCHA, paywalls, or private content. A
provider failure is data for the orchestrator, not a crash.
"""
from __future__ import annotations

import html as html_module
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

from bs4 import BeautifulSoup

from src.transcript_ingestion import (
    normalize_transcript_text,
    parse_transcript_content,
    parse_transcript_file,
    segments_from_cues,
)

logger = logging.getLogger("egypt_news.youtube_public_transcript")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
ARABIC_RANGE = ("\u0600", "\u06ff")
PUBLIC_PROVENANCE = frozenset({
    "publisher_public_transcript",
    "youtube_manual_caption",
    "youtube_auto_caption",
    "youtube_public_transcript_ui",
    "asr_from_public_audio",
})
MAX_TRANSCRIPT_BYTES = 5 * 1024 * 1024
MAX_HTML_BYTES = 8 * 1024 * 1024


class TranscriptUnavailable(RuntimeError):
    """A public route exists but did not yield a usable transcript."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True, slots=True)
class AcquiredPublicTranscript:
    text: str
    language: str
    provenance: str
    segments: tuple[Mapping[str, Any], ...]
    method: str
    provider: str
    source_url: str = ""
    model: str = ""
    timestamps_available: bool | None = None
    processing_seconds: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "provenance": self.provenance,
            "segments": [dict(segment) for segment in self.segments],
            "method": self.method,
            "provider": self.provider,
            "source_url": self.source_url,
            "model": self.model,
            "timestamps_available": self.timestamps_available,
            "processing_seconds": self.processing_seconds,
            "metadata": dict(self.metadata),
        }


def has_arabic(text: str) -> bool:
    return any(ARABIC_RANGE[0] <= char <= ARABIC_RANGE[1] for char in text)


def detect_language(text: str, default: str = "ar") -> str:
    if has_arabic(text):
        return "ar"
    latin = sum(1 for char in text if "a" <= char.lower() <= "z")
    return "en" if latin >= 20 else default


def _segments_payload(segments: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    return tuple({
        "sequence": int(segment.sequence),
        "start_ms": segment.start_ms,
        "end_ms": segment.end_ms,
        "text": segment.text,
        "speaker_label": segment.speaker_label,
        "discourse_role": segment.discourse_role.value,
    } for segment in segments)


_YOUTUBE_CAPTION_HOSTS = (
    "youtube.com",
    "youtu.be",
    "googlevideo.com",
    "ytimg.com",
    "youtube-nocookie.com",
)


def _default_fetch_text(url: str, *, timeout: float = 30.0,
                        max_bytes: int = MAX_HTML_BYTES,
                        allowed_domains: Sequence[str] | None = None) -> str:
    from src.url_safety import UnsafeURLError, safe_urlopen

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "ar,en;q=0.8",
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
        },
    )
    try:
        _final_url, raw, charset = safe_urlopen(
            request,
            timeout=timeout,
            allowed_domains=allowed_domains,
            max_bytes=max_bytes,
        )
        charset = charset or "utf-8"
    except UnsafeURLError as exc:
        raise TranscriptUnavailable(f"disallowed URL {url}: {exc}", retryable=False) from None
    except ValueError as exc:
        raise TranscriptUnavailable(str(exc), retryable=False) from None
    except HTTPError as exc:
        raise TranscriptUnavailable(f"HTTP {exc.code} while fetching {url}", retryable=exc.code >= 500) from None
    except (URLError, TimeoutError, OSError) as exc:
        raise TranscriptUnavailable(f"could not fetch {url}: {type(exc).__name__}", retryable=True) from None
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _extract_json_object(text: str, marker: str) -> dict[str, Any] | None:
    """Extract a balanced JSON object that follows a marker in HTML."""
    marker_index = text.find(marker)
    if marker_index < 0:
        return None
    start = text.find("{", marker_index)
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(text[start:index + 1])
                except json.JSONDecodeError:
                    return None
                return value if isinstance(value, dict) else None
    return None


def _find_caption_tracks(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        tracks = value.get("captionTracks")
        if isinstance(tracks, list):
            return [track for track in tracks if isinstance(track, dict)]
        for child in value.values():
            found = _find_caption_tracks(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_caption_tracks(child)
            if found:
                return found
    return []


def _rank_caption_track(track: Mapping[str, Any]) -> tuple[int, int, str]:
    language = str(track.get("languageCode") or track.get("language_code") or "").lower()
    is_arabic = language == "ar" or language.startswith("ar-")
    is_english = language == "en" or language.startswith("en-")
    is_auto = bool(track.get("is_generated")) or str(track.get("kind") or "").lower() == "asr"
    return (0 if is_arabic else 1 if is_english else 2, 1 if is_auto else 0, language)


def _rank_api_caption_track(track: Any) -> tuple[int, int, str]:
    language = str(getattr(track, "language_code", "") or "").lower()
    is_arabic = language == "ar" or language.startswith("ar-")
    is_english = language == "en" or language.startswith("en-")
    is_auto = bool(getattr(track, "is_generated", False))
    return (0 if is_arabic else 1 if is_english else 2, 1 if is_auto else 0, language)


def _parse_timestamped_lines(text: str) -> list[dict[str, Any]]:
    pattern = re.compile(
        r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:[.,](\d{1,3}))?\s+(.+?)\s*$"
    )
    cues: list[dict[str, Any]] = []
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2))
        seconds = int(match.group(3))
        millis = int((match.group(4) or "0").ljust(3, "0")[:3])
        start_ms = ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis
        body = normalize_transcript_text(match.group(5))
        if body:
            cues.append({"start_ms": start_ms, "end_ms": None, "text": body, "speaker_label": None})
    return cues


class PublisherTranscriptProvider:
    """Read a publisher's public transcript page or caption file."""

    method = "publisher_transcript"
    provider = "publisher_public_page"

    def __init__(self, fetch_text: Callable[..., str] | None = None,
                 *, timeout: float = 30.0) -> None:
        self._fetch_text = fetch_text or _default_fetch_text
        self.timeout = timeout

    def acquire(self, video: Mapping[str, Any]) -> AcquiredPublicTranscript:
        source_url = str(video.get("publisher_transcript_url") or "").strip()
        local_path = str(video.get("publisher_transcript_path") or "").strip()
        inline_text = str(video.get("publisher_transcript_text") or "").strip()
        if not (source_url or local_path or inline_text):
            raise TranscriptUnavailable("publisher transcript is not configured for this video")
        if local_path:
            import tempfile as _tempfile
            from src.url_safety import validate_safe_subpath

            project_root = Path(__file__).resolve().parents[1]
            allowed_roots = (
                project_root / "data",
                project_root / "tests",
                Path(_tempfile.gettempdir()),
            )
            try:
                path = validate_safe_subpath(local_path, allowed_roots)
            except ValueError:
                raise TranscriptUnavailable("configured publisher transcript file does not exist within allowed directories") from None
            if not path.is_file():
                raise TranscriptUnavailable("configured publisher transcript file does not exist")
            segments = parse_transcript_file(path)
            text = "\n".join(segment.text for segment in segments)
            return self._result(video, text, segments, str(path))
        if inline_text:
            return self._from_text(video, inline_text, source_url)
        assert source_url
        suffix = Path(urlparse(source_url).path).suffix.lower()
        content = self._fetch_text(source_url, timeout=self.timeout)
        if suffix in {".vtt", ".srt", ".txt"}:
            segments = parse_transcript_content(content, suffix)
            text = "\n".join(segment.text for segment in segments)
            return self._result(video, text, segments, source_url)
        return self._from_html(video, content, source_url)

    def _from_text(self, video: Mapping[str, Any], content: str,
                   source_url: str) -> AcquiredPublicTranscript:
        if "-->" in content:
            suffix = ".vtt" if content.lstrip().upper().startswith("WEBVTT") else ".srt"
            segments = parse_transcript_content(content, suffix)
            text = "\n".join(segment.text for segment in segments)
            return self._result(video, text, segments, source_url)
        cues = _parse_timestamped_lines(content)
        if len(cues) >= 2:
            segments = segments_from_cues(cues)
            text = "\n".join(segment.text for segment in segments)
            return self._result(video, text, segments, source_url)
        normalized = normalize_transcript_text(content)
        if not normalized:
            raise TranscriptUnavailable("publisher transcript text is empty")
        return self._untimed(video, normalized, source_url)

    def _from_html(self, video: Mapping[str, Any], content: str,
                   source_url: str) -> AcquiredPublicTranscript:
        soup = BeautifulSoup(content, "lxml")
        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()
        track = soup.find("track", attrs={"kind": re.compile("caption", re.I)})
        if track and track.get("src"):
            from urllib.parse import urljoin
            from src.url_safety import UnsafeURLError, validate_public_http_url

            caption_url = urljoin(source_url, str(track["src"]))
            try:
                validate_public_http_url(caption_url, resolve_dns=False)
            except UnsafeURLError as exc:
                raise TranscriptUnavailable(f"disallowed publisher caption URL: {exc}") from None
            suffix = Path(urlparse(caption_url).path).suffix.lower()
            if suffix not in {".vtt", ".srt", ".txt"}:
                suffix = ".vtt"
            caption_text = self._fetch_text(caption_url, timeout=self.timeout)
            segments = parse_transcript_content(caption_text, suffix)
            text = "\n".join(segment.text for segment in segments)
            return self._result(video, text, segments, caption_url)
        container = soup.select_one(
            "[data-transcript], #transcript, .transcript, .article-transcript, "
            "[itemprop='transcript'], [class*='transcript']"
        )
        if container is None:
            raise TranscriptUnavailable("publisher page contains no public transcript")
        raw = container.get_text("\n")
        cues = _parse_timestamped_lines(raw)
        if len(cues) >= 2:
            segments = segments_from_cues(cues)
            text = "\n".join(segment.text for segment in segments)
            return self._result(video, text, segments, source_url)
        normalized = normalize_transcript_text(raw)
        if not normalized:
            raise TranscriptUnavailable("publisher transcript container is empty")
        return self._untimed(video, normalized, source_url)

    def _result(self, video: Mapping[str, Any], text: str, segments: Sequence[Any],
                source_url: str) -> AcquiredPublicTranscript:
        if not text.strip():
            raise TranscriptUnavailable("publisher transcript is empty")
        return AcquiredPublicTranscript(
            text=text,
            language=detect_language(text),
            provenance="publisher_public_transcript",
            segments=_segments_payload(segments),
            method=self.method,
            provider=self.provider,
            source_url=source_url or str(video.get("original_url") or ""),
            timestamps_available=all(segment.start_ms is not None for segment in segments),
            metadata={"publisher_transcript_url": source_url},
        )

    def _untimed(self, video: Mapping[str, Any], text: str,
                 source_url: str) -> AcquiredPublicTranscript:
        return AcquiredPublicTranscript(
            text=text,
            language=detect_language(text),
            provenance="publisher_public_transcript",
            segments=({
                "sequence": 0, "start_ms": None, "end_ms": None, "text": text,
                "speaker_label": None, "discourse_role": "unknown",
            },),
            method=self.method,
            provider=self.provider,
            source_url=source_url or str(video.get("original_url") or ""),
            timestamps_available=False,
            metadata={"publisher_transcript_url": source_url, "timed": False},
        )


class YouTubeCaptionProvider:
    """Use the public YouTube transcript/caption endpoint via youtube-transcript-api."""

    method = "youtube_caption"
    provider = "youtube_transcript_api"

    def __init__(self, api_factory: Callable[[], Any] | None = None) -> None:
        self._api_factory = api_factory

    def acquire(self, video: Mapping[str, Any]) -> AcquiredPublicTranscript:
        video_id = str(video.get("video_id") or "").strip()
        if not video_id:
            raise TranscriptUnavailable("video_id is required for YouTube captions")
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
        except ImportError:
            raise TranscriptUnavailable("youtube-transcript-api is not installed") from None
        try:
            api = (self._api_factory or YouTubeTranscriptApi)()
            tracks = list(api.list(video_id))
        except Exception as exc:
            raise TranscriptUnavailable(
                f"YouTube caption listing failed: {type(exc).__name__}: {exc}", retryable=True
            ) from None
        if not tracks:
            raise TranscriptUnavailable("YouTube reports no public caption tracks")
        track = sorted(tracks, key=_rank_api_caption_track)[0]
        try:
            fetched = track.fetch()
        except Exception as exc:
            raise TranscriptUnavailable(
                f"YouTube caption fetch failed: {type(exc).__name__}: {exc}", retryable=True
            ) from None
        cues: list[dict[str, Any]] = []
        for snippet in fetched:
            text = normalize_transcript_text(str(getattr(snippet, "text", "") or ""))
            if not text:
                continue
            start = float(getattr(snippet, "start", 0.0) or 0.0)
            duration = float(getattr(snippet, "duration", 0.0) or 0.0)
            start_ms = max(0, int(round(start * 1000)))
            end_ms = start_ms + int(round(duration * 1000)) if duration > 0 else None
            cues.append({"start_ms": start_ms, "end_ms": end_ms, "text": text, "speaker_label": None})
        if not cues:
            raise TranscriptUnavailable("YouTube caption track contains no text")
        segments = segments_from_cues(cues)
        text = "\n".join(segment.text for segment in segments)
        language = str(getattr(track, "language_code", "") or "ar").lower()
        is_generated = bool(getattr(track, "is_generated", False))
        provenance = "youtube_auto_caption" if is_generated else "youtube_manual_caption"
        return AcquiredPublicTranscript(
            text=text,
            language=language,
            provenance=provenance,
            segments=_segments_payload(segments),
            method=self.method,
            provider=self.provider,
            source_url=str(video.get("original_url") or f"https://www.youtube.com/watch?v={video_id}"),
            timestamps_available=all(segment.start_ms is not None for segment in segments),
            metadata={
                "caption_language": language,
                "caption_kind": "auto" if is_generated else "manual",
                "track_name": str(getattr(track, "language", "") or ""),
            },
        )


class YouTubeVisibleTranscriptProvider:
    """Read the caption tracks exposed by the public watch page transcript UI."""

    method = "youtube_caption"
    provider = "youtube_watch_page_transcript"

    def __init__(self, fetch_text: Callable[..., str] | None = None,
                 *, timeout: float = 30.0) -> None:
        self._fetch_text = fetch_text or _default_fetch_text
        self.timeout = timeout

    def acquire(self, video: Mapping[str, Any]) -> AcquiredPublicTranscript:
        video_id = str(video.get("video_id") or "").strip()
        if not video_id:
            raise TranscriptUnavailable("video_id is required for the YouTube transcript UI")
        watch_url = f"https://www.youtube.com/watch?v={video_id}&hl=ar"
        page = self._fetch_text(watch_url, timeout=self.timeout)
        player = _extract_json_object(page, "ytInitialPlayerResponse")
        tracks = _find_caption_tracks(player or {})
        if not tracks:
            initial_data = _extract_json_object(page, "ytInitialData")
            tracks = _find_caption_tracks(initial_data or {})
        if not tracks:
            raise TranscriptUnavailable("public watch page exposes no transcript/caption tracks")
        track = sorted(tracks, key=_rank_caption_track)[0]
        base_url = str(track.get("baseUrl") or track.get("base_url") or "").strip()
        if not base_url:
            raise TranscriptUnavailable("selected YouTube caption track has no URL")
        from src.url_safety import UnsafeURLError, validate_public_http_url
        try:
            validate_public_http_url(
                base_url,
                allowed_domains=_YOUTUBE_CAPTION_HOSTS,
                resolve_dns=False,
            )
        except UnsafeURLError as exc:
            raise TranscriptUnavailable(f"disallowed YouTube caption URL: {exc}") from None
        separator = "&" if "?" in base_url else "?"
        transcript_url = base_url
        if "fmt=" not in transcript_url:
            transcript_url = f"{transcript_url}{separator}fmt=json3"
        payload_text = self._fetch_text(transcript_url, timeout=self.timeout)
        cues = self._parse_json3(payload_text)
        if not cues:
            cues = self._parse_xml(payload_text)
        if not cues:
            raise TranscriptUnavailable("YouTube transcript UI returned no timed text")
        segments = segments_from_cues(cues)
        text = "\n".join(segment.text for segment in segments)
        language = str(track.get("languageCode") or "ar").lower()
        is_auto = str(track.get("kind") or "").lower() == "asr"
        return AcquiredPublicTranscript(
            text=text,
            language=language,
            provenance="youtube_public_transcript_ui",
            segments=_segments_payload(segments),
            method=self.method,
            provider=self.provider,
            source_url=str(video.get("original_url") or f"https://www.youtube.com/watch?v={video_id}"),
            timestamps_available=all(segment.start_ms is not None for segment in segments),
            metadata={
                "caption_language": language,
                "caption_kind": "auto" if is_auto else "manual",
                "transcript_route": "visible_transcript_ui",
            },
        )

    @staticmethod
    def _parse_json3(value: str) -> list[dict[str, Any]]:
        try:
            payload = json.loads(value)
        except (ValueError, TypeError):
            return []
        events = payload.get("events") if isinstance(payload, dict) else None
        if not isinstance(events, list):
            return []
        cues: list[dict[str, Any]] = []
        for event in events:
            if not isinstance(event, dict) or not isinstance(event.get("segs"), list):
                continue
            text = normalize_transcript_text("".join(
                str(seg.get("utf8") or "") for seg in event["segs"] if isinstance(seg, dict)
            ))
            if not text:
                continue
            start_ms = max(0, int(event.get("tStartMs") or 0))
            duration = event.get("dDurationMs")
            end_ms = start_ms + int(duration) if isinstance(duration, (int, float)) and duration > 0 else None
            cues.append({"start_ms": start_ms, "end_ms": end_ms, "text": text, "speaker_label": None})
        return cues

    @staticmethod
    def _parse_xml(value: str) -> list[dict[str, Any]]:
        cues: list[dict[str, Any]] = []
        for match in re.finditer(
            r'<text[^>]*\bstart="([\d.]+)"[^>]*\bdur="([\d.]+)"[^>]*>(.*?)</text>',
            value, flags=re.DOTALL,
        ):
            text = normalize_transcript_text(html_module.unescape(re.sub(r"<[^>]+>", " ", match.group(3))))
            if not text:
                continue
            start_ms = max(0, int(round(float(match.group(1)) * 1000)))
            duration_ms = max(0, int(round(float(match.group(2)) * 1000)))
            cues.append({
                "start_ms": start_ms,
                "end_ms": start_ms + duration_ms if duration_ms > 0 else None,
                "text": text,
                "speaker_label": None,
            })
        return cues


@dataclass(frozen=True, slots=True)
class DownloadedAudio:
    path: Path
    duration_seconds: float | None
    title: str
    webpage_url: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AudioBundle:
    source_path: Path
    chunks: tuple[Any, ...]
    duration_seconds: float | None
    audio_dir: Path
    metadata: Mapping[str, Any] = field(default_factory=dict)


def resolve_ffmpeg_binary() -> str:
    explicit = os.environ.get("FFMPEG_BINARY", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit
    try:
        import imageio_ffmpeg
        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate and Path(candidate).is_file():
            return candidate
    except Exception:
        pass
    candidate = shutil.which("ffmpeg")
    if candidate:
        return candidate
    raise TranscriptUnavailable("FFmpeg is not installed or FFMPEG_BINARY is invalid")


class YouTubeAudioDownloader:
    """Download public audio with yt-dlp and split it into ordered WAV chunks."""

    method = "cohere"
    provider = "yt-dlp+ffmpeg"

    def __init__(
        self,
        *,
        audio_root: str | Path | None = None,
        ydl_factory: Callable[[Mapping[str, Any]], Any] | None = None,
        ffmpeg_binary: str | None = None,
        chunk_seconds: int = 540,
        timeout_seconds: float = 600.0,
        max_duration_seconds: int | None = None,
        max_filesize_mb: int | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[1]
        self.audio_root = Path(audio_root) if audio_root else project_root / "data" / "youtube_audio"
        self._ydl_factory = ydl_factory
        self._ffmpeg_binary = ffmpeg_binary
        self.chunk_seconds = max(60, int(chunk_seconds))
        self.timeout_seconds = float(timeout_seconds)
        self.max_duration_seconds = (
            int(max_duration_seconds) if max_duration_seconds and max_duration_seconds > 0 else None
        )
        self.max_filesize_mb = (
            int(max_filesize_mb) if max_filesize_mb and max_filesize_mb > 0 else None
        )

    def acquire(self, video: Mapping[str, Any]) -> AudioBundle:
        video_id = str(video.get("video_id") or "").strip()
        if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", video_id):
            raise TranscriptUnavailable("valid video_id is required for audio acquisition")
        audio_dir = (self.audio_root / video_id).resolve()
        try:
            audio_dir.relative_to(self.audio_root.resolve())
        except ValueError:
            raise TranscriptUnavailable("video_id resolves outside audio_root") from None
        audio_dir.mkdir(parents=True, exist_ok=True)
        downloaded = self.download(video, audio_dir)
        chunks = self.split_to_wav(downloaded.path, audio_dir / "chunks")
        return AudioBundle(
            source_path=downloaded.path,
            chunks=tuple(chunks),
            duration_seconds=downloaded.duration_seconds,
            audio_dir=audio_dir,
            metadata=dict(downloaded.metadata),
        )

    def _match_filter(self, info: Mapping[str, Any]) -> str | None:
        """Reject oversized media before yt-dlp starts downloading it."""
        if self.max_duration_seconds:
            try:
                duration = float(info.get("duration") or 0)
            except (TypeError, ValueError):
                duration = 0.0
            if duration > self.max_duration_seconds:
                return (
                    f"video duration {duration:.0f}s exceeds "
                    f"{self.max_duration_seconds}s limit"
                )
        if self.max_filesize_mb:
            raw_size = info.get("filesize") or info.get("filesize_approx")
            try:
                size = float(raw_size or 0)
            except (TypeError, ValueError):
                size = 0.0
            if size > self.max_filesize_mb * 1024 * 1024:
                return (
                    f"video size {size / (1024 * 1024):.1f} MB exceeds "
                    f"{self.max_filesize_mb} MB limit"
                )
        return None

    def download(self, video: Mapping[str, Any], audio_dir: Path) -> DownloadedAudio:
        video_id = str(video.get("video_id") or "").strip()
        url = str(video.get("original_url") or video.get("video_url")
                  or f"https://www.youtube.com/watch?v={video_id}")
        options = {
            "format": "bestaudio/best",
            "outtmpl": str(audio_dir / "%(id)s.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "retries": 2,
            "fragment_retries": 2,
            "socket_timeout": 30,
            "overwrites": True,
            "noprogress": True,
        }
        if self.max_duration_seconds or self.max_filesize_mb:
            options["match_filter"] = self._match_filter
        try:
            if self._ydl_factory is None:
                from yt_dlp import YoutubeDL
                ydl_factory = YoutubeDL
            else:
                ydl_factory = self._ydl_factory
            with ydl_factory(options) as ydl:
                info = ydl.extract_info(url, download=True)
                prepared = Path(ydl.prepare_filename(info))
        except Exception as exc:
            raise TranscriptUnavailable(
                f"public audio download failed: {type(exc).__name__}: {exc}", retryable=True
            ) from None
        if not prepared.is_file():
            candidates = [path for path in audio_dir.iterdir() if path.is_file() and path.suffix.lower() not in {".part", ".ytdl"}]
            if not candidates:
                raise TranscriptUnavailable("audio download produced no file", retryable=True)
            prepared = max(candidates, key=lambda path: path.stat().st_size)
        duration = info.get("duration") if isinstance(info, dict) else None
        try:
            duration_seconds = float(duration) if duration is not None else None
        except (TypeError, ValueError):
            duration_seconds = None
        if (
            self.max_duration_seconds
            and duration_seconds is not None
            and duration_seconds > self.max_duration_seconds
        ):
            prepared.unlink(missing_ok=True)
            raise TranscriptUnavailable(
                f"video duration {duration_seconds:.0f}s exceeds "
                f"{self.max_duration_seconds}s limit"
            )
        if self.max_filesize_mb:
            size = prepared.stat().st_size
            if size > self.max_filesize_mb * 1024 * 1024:
                prepared.unlink(missing_ok=True)
                raise TranscriptUnavailable(
                    f"audio file {size / (1024 * 1024):.1f} MB exceeds "
                    f"{self.max_filesize_mb} MB limit"
                )
        return DownloadedAudio(
            path=prepared,
            duration_seconds=duration_seconds,
            title=str(info.get("title") or "") if isinstance(info, dict) else "",
            webpage_url=str(info.get("webpage_url") or url) if isinstance(info, dict) else url,
            metadata={
                "ext": prepared.suffix.lower(),
                "filesize": prepared.stat().st_size,
                "duration_seconds": duration_seconds,
            },
        )

    def split_to_wav(self, source: str | Path, output_dir: str | Path) -> list[Any]:
        from src.cohere_audio_transcription import AudioChunk, wav_chunk

        source_path = Path(source)
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        for stale in destination.glob("chunk_*.wav"):
            stale.unlink(missing_ok=True)
        ffmpeg = self._ffmpeg_binary or resolve_ffmpeg_binary()
        output_pattern = destination / "chunk_%03d.wav"
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source_path), "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", "-f", "segment",
            "-segment_time", str(self.chunk_seconds), "-reset_timestamps", "1",
            str(output_pattern),
        ]
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=self.timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired:
            raise TranscriptUnavailable("FFmpeg audio conversion timed out", retryable=True) from None
        except OSError as exc:
            raise TranscriptUnavailable(f"FFmpeg could not start: {exc}") from None
        if completed.returncode != 0:
            detail = (completed.stderr or "").strip()[-400:]
            raise TranscriptUnavailable(f"FFmpeg audio conversion failed: {detail}", retryable=True)
        files = sorted(destination.glob("chunk_*.wav"))
        if not files:
            raise TranscriptUnavailable("FFmpeg produced no audio chunks", retryable=True)
        chunks: list[AudioChunk] = []
        cursor_ms = 0
        for path in files:
            chunk = wav_chunk(path, start_ms=cursor_ms)
            if path.stat().st_size > 25 * 1024 * 1024:
                raise TranscriptUnavailable(
                    f"audio chunk {path.name} exceeds the Cohere 25 MB limit"
                )
            chunks.append(chunk)
            cursor_ms = chunk.end_ms
        return chunks


def build_providers(
    *,
    publisher_fetch: Callable[..., str] | None = None,
    youtube_api_factory: Callable[[], Any] | None = None,
    visible_fetch: Callable[..., str] | None = None,
) -> tuple[PublisherTranscriptProvider, YouTubeCaptionProvider, YouTubeVisibleTranscriptProvider]:
    return (
        PublisherTranscriptProvider(fetch_text=publisher_fetch),
        YouTubeCaptionProvider(api_factory=youtube_api_factory),
        YouTubeVisibleTranscriptProvider(fetch_text=visible_fetch),
    )
