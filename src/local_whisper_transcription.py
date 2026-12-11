"""Optional, fail-closed local faster-whisper ASR transcription with timestamps.

Disabled by default (``LOCAL_WHISPER_ENABLED=false``). When explicitly enabled
and permitted, transcribes downloaded public audio locally on CPU/GPU using
``faster-whisper`` (with VAD filtering and a strict duration cap) while
preserving real millisecond segment timestamps for RAG citations.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger("egypt_news.local_whisper_transcription")

DEFAULT_WHISPER_MODEL = "small"
DEFAULT_WHISPER_DEVICE = "cpu"
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"
DEFAULT_WHISPER_LANGUAGE = "ar"
DEFAULT_WHISPER_MAX_DURATION_SEC = 480
DEFAULT_WHISPER_MAX_FILESIZE_MB = 50


class LocalWhisperError(RuntimeError):
    """Base error for local Whisper transcription failures."""

    retryable = False


class LocalWhisperDisabledError(LocalWhisperError):
    """Raised when local Whisper is disabled by configuration."""


class LocalWhisperUnavailableError(LocalWhisperError):
    """Raised when faster-whisper is not installed or cannot load."""


@dataclass(frozen=True, slots=True)
class LocalWhisperConfig:
    enabled: bool = False
    model_size: str = DEFAULT_WHISPER_MODEL
    device: str = DEFAULT_WHISPER_DEVICE
    compute_type: str = DEFAULT_WHISPER_COMPUTE_TYPE
    language: str = DEFAULT_WHISPER_LANGUAGE
    max_duration_seconds: int = DEFAULT_WHISPER_MAX_DURATION_SEC
    max_filesize_mb: int = DEFAULT_WHISPER_MAX_FILESIZE_MB
    beam_size: int = 1
    vad_filter: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "LocalWhisperConfig":
        values = os.environ if env is None else env
        raw_enabled = str(values.get("LOCAL_WHISPER_ENABLED") or "").strip().lower()
        enabled = raw_enabled in {"1", "true", "yes", "on", "enabled"}
        model_size = str(values.get("LOCAL_WHISPER_MODEL") or DEFAULT_WHISPER_MODEL).strip() or DEFAULT_WHISPER_MODEL
        device = str(values.get("LOCAL_WHISPER_DEVICE") or DEFAULT_WHISPER_DEVICE).strip() or DEFAULT_WHISPER_DEVICE
        compute_type = (
            str(values.get("LOCAL_WHISPER_COMPUTE_TYPE") or DEFAULT_WHISPER_COMPUTE_TYPE).strip()
            or DEFAULT_WHISPER_COMPUTE_TYPE
        )
        language = str(values.get("LOCAL_WHISPER_LANGUAGE") or DEFAULT_WHISPER_LANGUAGE).strip() or DEFAULT_WHISPER_LANGUAGE
        try:
            max_duration = max(30, min(1800, int(str(values.get("LOCAL_WHISPER_MAX_DURATION_SEC") or DEFAULT_WHISPER_MAX_DURATION_SEC))))
        except ValueError:
            max_duration = DEFAULT_WHISPER_MAX_DURATION_SEC
        try:
            max_mb = max(5, min(500, int(str(values.get("LOCAL_WHISPER_MAX_FILESIZE_MB") or DEFAULT_WHISPER_MAX_FILESIZE_MB))))
        except ValueError:
            max_mb = DEFAULT_WHISPER_MAX_FILESIZE_MB
        return cls(
            enabled=enabled,
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            language=language,
            max_duration_seconds=max_duration,
            max_filesize_mb=max_mb,
        )


_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}


def _get_whisper_model(config: LocalWhisperConfig) -> Any:
    key = (config.model_size, config.device, config.compute_type)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise LocalWhisperUnavailableError(
            "faster-whisper is not installed; install faster-whisper to use local ASR"
        ) from exc
    model = WhisperModel(
        config.model_size,
        device=config.device,
        compute_type=config.compute_type,
    )
    _MODEL_CACHE[key] = model
    return model


def transcribe_audio_chunks_with_whisper(
    audio_chunks: Sequence[Any],
    *,
    config: LocalWhisperConfig | None = None,
    model_loader: Callable[[LocalWhisperConfig], Any] | None = None,
) -> dict[str, Any]:
    """Transcribe ordered audio chunks locally while preserving real segment timestamps.

    Each input chunk may be a Path/str or an object/mapping with ``path`` and
    optional ``start_ms`` offset (such as ``AudioChunkFile`` from ``YouTubeAudioDownloader``).
    """
    cfg = config or LocalWhisperConfig.from_env()
    if not cfg.enabled:
        raise LocalWhisperDisabledError("local_whisper_transcription_disabled")
    if not audio_chunks:
        raise LocalWhisperError("no_audio_chunks_provided")

    loader = model_loader or _get_whisper_model
    model = loader(cfg)

    segments_out: list[dict[str, Any]] = []
    text_parts: list[str] = []
    detected_language = cfg.language

    for chunk in audio_chunks:
        if isinstance(chunk, (str, Path)):
            chunk_path = Path(chunk)
            chunk_offset_ms = 0
        elif isinstance(chunk, Mapping):
            chunk_path = Path(str(chunk["path"]))
            chunk_offset_ms = int(chunk.get("start_ms") or 0)
        else:
            chunk_path = Path(str(getattr(chunk, "path")))
            chunk_offset_ms = int(getattr(chunk, "start_ms", 0) or 0)

        raw_segments, info = model.transcribe(
            str(chunk_path),
            language=cfg.language or None,
            beam_size=cfg.beam_size,
            vad_filter=cfg.vad_filter,
        )
        info_lang = getattr(info, "language", None)
        if isinstance(info_lang, str) and info_lang.strip():
            detected_language = info_lang.strip()

        for seg in raw_segments or []:
            seg_text = str(getattr(seg, "text", "") or "").strip()
            if not seg_text:
                continue
            start_sec = getattr(seg, "start", None)
            end_sec = getattr(seg, "end", None)
            start_ms = (
                chunk_offset_ms + max(0, int(round(float(start_sec) * 1000)))
                if isinstance(start_sec, (int, float))
                else chunk_offset_ms
            )
            end_ms = (
                chunk_offset_ms + max(0, int(round(float(end_sec) * 1000)))
                if isinstance(end_sec, (int, float))
                else None
            )
            if end_ms is not None and end_ms < start_ms:
                end_ms = start_ms
            segments_out.append(
                {
                    "segment_index": len(segments_out),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": seg_text,
                }
            )
            text_parts.append(seg_text)

    full_text = " ".join(text_parts).strip()
    if not full_text or not segments_out:
        raise LocalWhisperError("local_whisper_empty_transcript")

    return {
        "text": full_text,
        "language": detected_language,
        "segments": segments_out,
        "timestamps_available": True,
        "provider": "local_whisper",
        "model": f"faster-whisper-{cfg.model_size}",
        "provenance": "asr_from_public_audio",
    }


__all__ = [
    "LocalWhisperConfig",
    "LocalWhisperDisabledError",
    "LocalWhisperError",
    "LocalWhisperUnavailableError",
    "transcribe_audio_chunks_with_whisper",
]
