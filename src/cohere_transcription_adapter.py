"""Opt-in adapter for an operator-supplied internal transcription endpoint.

Nothing here reads endpoint configuration from .env, fetches media, starts jobs,
or contacts the service on import. Callers must enable it and explicitly attest
to per-job approval, media rights, and service approval.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import socket
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

logger = logging.getLogger("egypt_news.cohere_transcription")
_REQUEST_LOCK = threading.Lock()

SUPPORTED_MEDIA_SUFFIXES = frozenset({
    ".aac", ".aiff", ".avi", ".flac", ".m4a", ".m4v", ".mka", ".mkv",
    ".mov", ".mp3", ".mp4", ".mpeg", ".mpg", ".ogg", ".opus", ".wav",
    ".webm", ".wma", ".wmv",
})
MAX_DURATION_SECONDS = 3600


class CohereTranscriptionError(RuntimeError):
    """Safe, non-sensitive description of an adapter failure."""


class TranscriptTimestampsUnavailable(CohereTranscriptionError):
    """The service returned plain text but the current RAG schema requires times."""


@dataclass(frozen=True, slots=True)
class CohereTranscriptResult:
    text: str
    language: str
    duration_s: float
    engine: str
    seconds: float | None
    timing_available: bool = False
    provenance: str = "asr_from_authorized_audio"
    segments: tuple[dict[str, Any], ...] = ()

    def to_ingestion_segments(self) -> list[dict[str, Any]]:
        """Return only real provider segments; never fabricate timestamps."""
        if not self.segments:
            raise TranscriptTimestampsUnavailable(
                "Cohere returned unsegmented text; no timestamps were invented. "
                "The transcript can be staged as untimed, but timed retrieval cannot cite offsets."
            )
        return [dict(segment) for segment in self.segments]


class CohereTranscriptionAdapter:
    """Serialize and submit an already-authorized local media file after opt-in."""

    def __init__(self, endpoint: str, *, enabled: bool = False, timeout_seconds: float = 120,
                 max_file_bytes: int = 50 * 1024 * 1024,
                 max_response_bytes: int = 20 * 1024 * 1024,
                 opener: Callable[..., Any] | None = None) -> None:
        if not endpoint:
            raise ValueError("an endpoint must be supplied explicitly; no endpoint is read from environment")
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("endpoint must be an HTTP(S) URL without embedded credentials")
        if timeout_seconds <= 0 or max_file_bytes <= 0 or max_response_bytes <= 0:
            raise ValueError("timeout and size limits must be positive")
        self.endpoint = endpoint
        self.enabled = bool(enabled)
        self.timeout_seconds = float(timeout_seconds)
        self.max_file_bytes = int(max_file_bytes)
        self.max_response_bytes = int(max_response_bytes)
        self._opener = opener or urlopen

    def transcribe(self, media_path: str | Path, *, max_seconds: int = 600,
                   job_approved: bool = False, media_authorized: bool = False,
                   service_approved: bool = False) -> CohereTranscriptResult:
        if not self.enabled:
            raise PermissionError("Cohere adapter is disabled; enable it only for a specifically approved job")
        if not (job_approved and media_authorized and service_approved):
            raise PermissionError("job approval, media-processing authorization, and service approval are all required")
        if isinstance(max_seconds, bool) or not isinstance(max_seconds, int) or not 1 <= max_seconds <= MAX_DURATION_SECONDS:
            raise ValueError(f"max_seconds must be an integer from 1 to {MAX_DURATION_SECONDS}")
        path = Path(media_path)
        if path.suffix.lower() not in SUPPORTED_MEDIA_SUFFIXES:
            raise ValueError("unsupported audio/video file format")
        if not path.is_file():
            raise FileNotFoundError("authorized local media file does not exist")
        size = path.stat().st_size
        if size <= 0 or size > self.max_file_bytes:
            raise ValueError(f"media file size must be between 1 and {self.max_file_bytes} bytes")

        job_id = uuid.uuid4().hex
        logger.info("Cohere transcription job=%s status=waiting", job_id)
        with _REQUEST_LOCK:
            logger.info("Cohere transcription job=%s status=started", job_id)
            boundary = "----EgyptNewsTranscript" + uuid.uuid4().hex
            body = self._multipart_body(boundary, path, max_seconds, self.max_file_bytes)
            request = Request(
                self.endpoint,
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                         "Content-Length": str(len(body))},
                method="POST",
            )
            try:
                with self._opener(request, timeout=self.timeout_seconds) as response:
                    raw = response.read(self.max_response_bytes + 1)
                if len(raw) > self.max_response_bytes:
                    raise CohereTranscriptionError("transcription response exceeded configured response-size limit")
            except HTTPError as exc:
                logger.warning("Cohere transcription job=%s status=http_%s", job_id, exc.code)
                raise CohereTranscriptionError(f"transcription service returned HTTP {exc.code}") from None
            except (URLError, TimeoutError, socket.timeout, OSError) as exc:
                logger.warning("Cohere transcription job=%s status=connection_error type=%s",
                               job_id, type(exc).__name__)
                raise CohereTranscriptionError("transcription service connection failed or timed out") from None

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise CohereTranscriptionError("transcription service returned malformed JSON") from None
        if not isinstance(payload, dict):
            raise CohereTranscriptionError("transcription service returned an invalid response object")
        text = payload.get("text")
        language = str(payload.get("language") or "").strip().lower()
        if not isinstance(text, str) or not text.strip():
            raise CohereTranscriptionError("transcription response omitted non-empty text")
        if language not in {"ar", "ara", "arabic"} and not language.startswith("ar-"):
            raise CohereTranscriptionError("transcription service did not return Arabic language output")
        try:
            duration = float(payload["duration_s"])
            seconds = float(payload["seconds"]) if payload.get("seconds") is not None else None
        except (KeyError, TypeError, ValueError):
            raise CohereTranscriptionError("transcription response omitted valid duration_s") from None
        if duration <= 0 or duration > max_seconds:
            raise CohereTranscriptionError("reported media duration is outside the requested duration limit")
        engine = str(payload.get("engine") or "").strip()
        if engine and engine.lower() != "cohere":
            raise CohereTranscriptionError("transcription service returned an unexpected engine")
        segments: list[dict[str, Any]] = []
        raw_segments = payload.get("segments")
        if isinstance(raw_segments, list) and raw_segments:
            parsed: list[dict[str, Any]] = []
            for index, raw in enumerate(raw_segments):
                if not isinstance(raw, dict):
                    raise CohereTranscriptionError("transcription response contained an invalid segment")
                segment_text = str(raw.get("text") or "").strip()
                start_ms = raw.get("start_ms")
                end_ms = raw.get("end_ms")
                if not segment_text:
                    continue
                if not isinstance(start_ms, int) or isinstance(start_ms, bool) or start_ms < 0:
                    parsed = []
                    break
                if end_ms is not None and (not isinstance(end_ms, int) or isinstance(end_ms, bool) or end_ms < start_ms):
                    parsed = []
                    break
                parsed.append({
                    "sequence": int(raw.get("sequence", index)),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": segment_text,
                    "speaker_label": (str(raw["speaker_label"]).strip() or None)
                    if raw.get("speaker_label") is not None else None,
                    "discourse_role": str(raw.get("discourse_role") or "unknown"),
                })
            if parsed:
                segments = parsed
        logger.info("Cohere transcription job=%s status=completed language=ar duration_s=%.3f",
                    job_id, duration)
        return CohereTranscriptResult(text=text.strip(), language=language, duration_s=duration,
                                      engine=engine or "cohere", seconds=seconds,
                                      timing_available=bool(segments), segments=tuple(segments))

    @staticmethod
    def _multipart_body(boundary: str, path: Path, max_seconds: int, max_file_bytes: int) -> bytes:
        with path.open("rb") as source:
            file_content = source.read(max_file_bytes + 1)
        if len(file_content) > max_file_bytes:
            raise ValueError("media file size exceeds the configured limit")
        safe_name = path.name.replace('"', "_").replace("\r", "_").replace("\n", "_")
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        marker = boundary.encode("ascii")
        parts = []
        for name, value in (("engine", "cohere"), ("language", "ar"), ("max_seconds", str(max_seconds))):
            parts.extend([b"--" + marker + b"\r\n",
                          f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("ascii"),
                          value.encode("ascii") + b"\r\n"])
        parts.extend([b"--" + marker + b"\r\n",
                      f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'.encode("utf-8"),
                      f"Content-Type: {mime_type}\r\n\r\n".encode("ascii"), file_content, b"\r\n",
                      b"--" + marker + b"--\r\n"])
        return b"".join(parts)
