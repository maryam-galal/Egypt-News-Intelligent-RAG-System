"""Cohere Audio Transcriptions API client and multi-chunk transcriber.

Official endpoint: POST https://api.cohere.com/v2/audio/transcriptions

The API returns plain text for one uploaded file. Timestamps for multi-chunk
audio are derived from the real chunk offsets produced by FFmpeg; they are not
invented inside a chunk. This module never reports success for an empty text
response and classifies failures as retryable or permanent.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import os
import socket
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

logger = logging.getLogger("egypt_news.cohere_audio_transcription")

OFFICIAL_ENDPOINT = "https://api.cohere.com/v2/audio/transcriptions"
DEFAULT_MODEL = "cohere-transcribe-arabic-07-2026"
DEFAULT_LANGUAGE = "ar"
DEFAULT_TIMEOUT_SECONDS = 120.0
COHERE_MAX_FILE_BYTES = 25 * 1024 * 1024
SUPPORTED_COHERE_SUFFIXES = frozenset({".flac", ".mp3", ".mpeg", ".mpga", ".ogg", ".wav"})


class CohereTranscriptionError(RuntimeError):
    """Base class for safe, non-sensitive Cohere failures."""

    retryable = False
    status_code: int | None = None

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CohereConfigurationError(CohereTranscriptionError):
    """The API key or request configuration is missing/invalid."""


class CohereAuthError(CohereTranscriptionError):
    """Authentication or authorization failed; retrying is pointless."""


class CohereRateLimitError(CohereTranscriptionError):
    retryable = True

    def __init__(self, message: str, *, retry_after: float | None = None,
                 status_code: int | None = None) -> None:
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after


class CohereServiceUnavailableError(CohereTranscriptionError):
    retryable = True


class CohereTimeoutError(CohereTranscriptionError):
    retryable = True


class CohereRequestError(CohereTranscriptionError):
    """Malformed request, unsupported format, or rejected file."""


class CohereFileTooLargeError(CohereRequestError):
    pass


class CohereEmptyTranscriptError(CohereTranscriptionError):
    """The service answered successfully but returned no usable text."""


@dataclass(frozen=True, slots=True)
class CohereConfig:
    api_key: str
    model: str = DEFAULT_MODEL
    language: str = DEFAULT_LANGUAGE
    enabled: bool = False
    endpoint: str = OFFICIAL_ENDPOINT
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_file_bytes: int = COHERE_MAX_FILE_BYTES
    max_response_bytes: int = 5 * 1024 * 1024

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "CohereConfig":
        values = os.environ if env is None else env
        api_key = str(values.get("COHERE_API_KEY") or "").strip()
        raw_enabled = str(values.get("COHERE_TRANSCRIPTION_ENABLED") or "").strip().lower()
        if raw_enabled in {"1", "true", "yes", "on"}:
            enabled = True
        else:
            enabled = False
        try:
            timeout = float(values.get("COHERE_TRANSCRIPTION_TIMEOUT_SECONDS") or DEFAULT_TIMEOUT_SECONDS)
        except ValueError:
            timeout = DEFAULT_TIMEOUT_SECONDS
        if timeout <= 0:
            timeout = DEFAULT_TIMEOUT_SECONDS
        return cls(
            api_key=api_key,
            model=str(values.get("COHERE_TRANSCRIPTION_MODEL") or DEFAULT_MODEL).strip(),
            language=str(values.get("COHERE_TRANSCRIPTION_LANGUAGE") or DEFAULT_LANGUAGE).strip().lower(),
            enabled=enabled,
            endpoint=str(values.get("COHERE_TRANSCRIPTION_ENDPOINT") or OFFICIAL_ENDPOINT).strip(),
            timeout_seconds=timeout,
        )

    def validate(self) -> None:
        if not self.enabled:
            raise CohereConfigurationError("Cohere transcription is disabled")
        if not self.api_key:
            raise CohereConfigurationError("COHERE_API_KEY is required when Cohere transcription is enabled")
        parsed = urlsplit(self.endpoint)
        if parsed.scheme != "https" or not parsed.netloc:
            raise CohereConfigurationError("Cohere transcription endpoint must be an HTTPS URL")
        host = (parsed.hostname or "").lower()
        if not (host in {"api.cohere.com", "api.cohere.ai"} or host.endswith(".cohere.com") or host.endswith(".cohere.ai")):
            raise CohereConfigurationError("Cohere transcription endpoint must target an official Cohere host")
        if not self.model:
            raise CohereConfigurationError("COHERE_TRANSCRIPTION_MODEL must not be empty")
        if not self.language:
            raise CohereConfigurationError("COHERE_TRANSCRIPTION_LANGUAGE must not be empty")


@dataclass(frozen=True, slots=True)
class CohereFileResult:
    text: str
    language: str
    model: str
    status_code: int = 200

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "model": self.model,
            "status_code": self.status_code,
        }


class CohereAudioClient:
    """Minimal, injectable client for the official multipart endpoint."""

    def __init__(
        self,
        config: CohereConfig,
        *,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._opener = opener or urlopen

    def transcribe_file(self, media_path: str | Path) -> CohereFileResult:
        self.config.validate()
        path = Path(media_path)
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_COHERE_SUFFIXES:
            raise CohereRequestError(
                f"unsupported audio format {suffix or '<none>'}; expected one of "
                + ", ".join(sorted(SUPPORTED_COHERE_SUFFIXES))
            )
        if not path.is_file():
            raise CohereRequestError("audio file does not exist")
        size = path.stat().st_size
        if size <= 0:
            raise CohereRequestError("audio file is empty")
        if size > self.config.max_file_bytes:
            raise CohereFileTooLargeError(
                f"audio file is {size} bytes; Cohere accepts at most {self.config.max_file_bytes} bytes"
            )

        job_id = uuid.uuid4().hex[:12]
        boundary = "----EgyptNewsCohere" + uuid.uuid4().hex
        body = self._multipart_body(boundary, path)
        request = Request(
            self.config.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
                "Accept": "application/json",
            },
            method="POST",
        )
        logger.info(
            "Cohere audio job=%s status=started bytes=%s model=%s language=%s",
            job_id, size, self.config.model, self.config.language,
        )
        try:
            with self._opener(request, timeout=self.config.timeout_seconds) as response:
                status_code = int(getattr(response, "status", 200) or 200)
                raw = response.read(self.config.max_response_bytes + 1)
        except HTTPError as exc:
            raise self._http_error(exc, job_id) from None
        except (TimeoutError, socket.timeout) as exc:
            logger.warning("Cohere audio job=%s status=timeout type=%s", job_id, type(exc).__name__)
            raise CohereTimeoutError("Cohere transcription request timed out") from None
        except URLError as exc:
            reason = getattr(exc, "reason", None)
            if isinstance(reason, (TimeoutError, socket.timeout)):
                logger.warning("Cohere audio job=%s status=timeout", job_id)
                raise CohereTimeoutError("Cohere transcription request timed out") from None
            logger.warning("Cohere audio job=%s status=connection_error type=%s", job_id, type(exc).__name__)
            raise CohereServiceUnavailableError("Cohere transcription service could not be reached") from None
        except OSError as exc:
            logger.warning("Cohere audio job=%s status=os_error type=%s", job_id, type(exc).__name__)
            raise CohereServiceUnavailableError("Cohere transcription service connection failed") from None

        if len(raw) > self.config.max_response_bytes:
            raise CohereTranscriptionError("Cohere transcription response exceeded the configured size limit")
        if status_code >= 400:
            # A non-HTTPError response object may carry an error status.
            if status_code in {401, 403, 498}:
                raise CohereAuthError("Cohere rejected the API key", status_code=status_code)
            if status_code == 429:
                raise CohereRateLimitError("Cohere rate limit exceeded", status_code=status_code)
            if status_code >= 500:
                raise CohereServiceUnavailableError(
                    f"Cohere transcription service returned HTTP {status_code}", status_code=status_code
                )
            raise CohereRequestError(
                f"Cohere transcription request was rejected with HTTP {status_code}", status_code=status_code
            )

        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise CohereTranscriptionError("Cohere returned malformed JSON") from None
        if not isinstance(payload, dict):
            raise CohereTranscriptionError("Cohere returned an invalid response object")
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            raise CohereEmptyTranscriptError("Cohere returned no transcript text")
        logger.info("Cohere audio job=%s status=completed chars=%s", job_id, len(text.strip()))
        return CohereFileResult(
            text=text.strip(),
            language=self.config.language,
            model=self.config.model,
            status_code=status_code,
        )

    def _http_error(self, exc: HTTPError, job_id: str) -> CohereTranscriptionError:
        status_code = int(getattr(exc, "code", 0) or 0)
        logger.warning("Cohere audio job=%s status=http_%s", job_id, status_code)
        if status_code in {401, 403, 498}:
            return CohereAuthError("Cohere rejected the API key", status_code=status_code)
        if status_code == 429:
            return CohereRateLimitError(
                "Cohere rate limit exceeded",
                retry_after=_retry_after_seconds(exc),
                status_code=status_code,
            )
        if status_code >= 500:
            return CohereServiceUnavailableError(
                f"Cohere transcription service returned HTTP {status_code}", status_code=status_code
            )
        return CohereRequestError(
            f"Cohere transcription request was rejected with HTTP {status_code}", status_code=status_code
        )

    def _multipart_body(self, boundary: str, path: Path) -> bytes:
        marker = boundary.encode("ascii")
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        safe_name = path.name.replace('"', "_").replace("\r", "_").replace("\n", "_")
        parts: list[bytes] = []
        for name, value in (
            ("model", self.config.model),
            ("language", self.config.language),
        ):
            parts.extend([
                b"--" + marker + b"\r\n",
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("ascii"),
                value.encode("utf-8") + b"\r\n",
            ])
        parts.extend([
            b"--" + marker + b"\r\n",
            f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'.encode("utf-8"),
            f"Content-Type: {mime_type}\r\n\r\n".encode("ascii"),
            path.read_bytes(),
            b"\r\n",
            b"--" + marker + b"--\r\n",
        ])
        return b"".join(parts)


def _retry_after_seconds(exc: HTTPError) -> float | None:
    headers = getattr(exc, "headers", None)
    if not headers:
        return None
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return max(0.0, value)


@dataclass(frozen=True, slots=True)
class AudioChunk:
    path: Path
    start_ms: int
    end_ms: int

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


@dataclass(frozen=True, slots=True)
class CohereCombinedTranscript:
    text: str
    language: str
    model: str
    segments: tuple[dict[str, Any], ...]
    chunk_count: int
    provider: str = "cohere"
    retries_used: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "model": self.model,
            "segments": [dict(segment) for segment in self.segments],
            "chunk_count": self.chunk_count,
            "provider": self.provider,
            "retries_used": self.retries_used,
        }


class CohereAudioTranscriber:
    """Transcribe ordered WAV chunks and preserve their real offsets."""

    def __init__(
        self,
        client: CohereAudioClient,
        *,
        max_retries: int = 2,
        retry_backoff_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.client = client
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._sleep = sleep

    def transcribe_chunks(self, chunks: Sequence[AudioChunk]) -> CohereCombinedTranscript:
        if not chunks:
            raise CohereTranscriptionError("no audio chunks were supplied")
        ordered = sorted(chunks, key=lambda chunk: chunk.start_ms)
        if [chunk.start_ms for chunk in ordered] != [chunk.start_ms for chunk in chunks]:
            raise CohereTranscriptionError("audio chunks must be supplied in chronological order")
        texts: list[str] = []
        segments: list[dict[str, Any]] = []
        retries_used = 0
        language = self.client.config.language
        model = self.client.config.model
        for sequence, chunk in enumerate(ordered):
            result, attempts = self._transcribe_with_retry(chunk.path)
            retries_used += max(0, attempts - 1)
            text = " ".join(str(result.text or "").split())
            if not text:
                raise CohereEmptyTranscriptError(f"Cohere returned no text for chunk {sequence}")
            texts.append(text)
            segments.append({
                "sequence": sequence,
                "start_ms": int(chunk.start_ms),
                "end_ms": int(chunk.end_ms),
                "text": text,
                "speaker_label": None,
                "discourse_role": "unknown",
            })
            language = result.language or language
            model = result.model or model
        combined = "\n".join(texts).strip()
        if not combined:
            raise CohereEmptyTranscriptError("Cohere returned no transcript text for any chunk")
        return CohereCombinedTranscript(
            text=combined,
            language=language,
            model=model,
            segments=tuple(segments),
            chunk_count=len(ordered),
            retries_used=retries_used,
        )

    def _transcribe_with_retry(self, path: Path) -> tuple[CohereFileResult, int]:
        last_error: CohereTranscriptionError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self.client.transcribe_file(path), attempt + 1
            except CohereTranscriptionError as exc:
                last_error = exc
                if not exc.retryable or attempt >= self.max_retries:
                    raise
                delay = self.retry_backoff_seconds * (2 ** attempt)
                if isinstance(exc, CohereRateLimitError) and exc.retry_after is not None:
                    delay = max(delay, exc.retry_after)
                logger.warning(
                    "Cohere chunk retry attempt=%s delay=%.1fs reason=%s",
                    attempt + 1, delay, type(exc).__name__,
                )
                self._sleep(delay)
        assert last_error is not None
        raise last_error


def wav_chunk(path: str | Path, *, start_ms: int = 0) -> AudioChunk:
    """Read exact duration from a PCM WAV chunk produced by FFmpeg."""
    source = Path(path)
    with wave.open(str(source), "rb") as handle:
        frame_rate = handle.getframerate()
        frames = handle.getnframes()
    if frame_rate <= 0:
        raise CohereTranscriptionError(f"invalid WAV frame rate in {source.name}")
    duration_ms = int(round(frames * 1000 / frame_rate))
    if duration_ms <= 0:
        raise CohereTranscriptionError(f"empty WAV chunk {source.name}")
    return AudioChunk(path=source, start_ms=int(start_ms), end_ms=int(start_ms) + duration_ms)
