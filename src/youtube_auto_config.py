"""Configuration for scheduled, keyword-driven YouTube collection.

All limits are environment-driven so the Airflow DAG and the API share one
source of truth. Values are clamped to safe bounds; invalid values fall back
to the documented defaults instead of breaking DAG parsing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    value = str(env.get(name, "")).strip().lower()
    if not value:
        return default
    if value in {"1", "true", "yes", "on", "enabled"}:
        return True
    if value in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _env_int(
    env: Mapping[str, str], name: str, default: int, *, minimum: int, maximum: int
) -> int:
    try:
        value = int(str(env.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def _env_float(
    env: Mapping[str, str], name: str, default: float, *, minimum: float, maximum: float
) -> float:
    try:
        value = float(str(env.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class AutoCollectionConfig:
    enabled: bool = True
    mode: str = "incremental"
    historical_days: int = 7
    incremental_overlap_hours: float = 6.0
    max_keywords_per_run: int = 8
    max_extracted_keywords: int = 40
    keyword_cooldown_hours: float = 12.0
    article_lookback_days: int = 2
    min_entity_frequency: int = 2
    max_api_requests_per_run: int = 20
    max_results_per_keyword: int = 10
    max_candidates: int = 40
    max_acquisitions: int = 3
    min_relevance: float = 0.20
    max_duration_seconds: int = 1800
    max_filesize_mb: int = 100
    audio_chunk_seconds: int = 540
    ffmpeg_timeout_seconds: float = 600.0
    api_timeout_seconds: float = 20.0
    api_retries: int = 2
    acquisition_max_retries: int = 1
    allow_cohere: bool = False
    allow_local_whisper: bool = False
    keep_audio: bool = False
    channel_feeds_enabled: bool = True
    channel_feeds_limit_per_tab: int = 5
    channel_feeds_include_shorts: bool = True
    channel_feeds_include_videos: bool = True
    gold_enrichment_enabled: bool = True
    acquisition_concurrency: int = 1
    embedding_batch_size: int = 32
    region_code: str = "EG"
    relevance_language: str = "ar"
    freshness_days: int = 30
    cooldown_hours: float = 24.0
    retry_backoff_hours: float = 24.0
    max_retry_backoff_hours: float = 168.0
    approval_ttl_minutes: int = 30
    audio_root: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AutoCollectionConfig":
        if env is None:
            try:
                from src.db_loader import _load_env_file

                _load_env_file()
            except Exception:
                pass
        source = env if env is not None else os.environ
        project_root = Path(__file__).resolve().parents[1]
        mode = str(source.get("YOUTUBE_AUTO_MODE", "incremental")).strip().lower()
        if mode not in {"incremental", "historical"}:
            mode = "incremental"
        region = str(source.get("YOUTUBE_AUTO_REGION_CODE", "EG")).strip().upper() or "EG"
        language = str(source.get("YOUTUBE_AUTO_RELEVANCE_LANGUAGE", "ar")).strip() or "ar"
        audio_root = str(source.get("YOUTUBE_AUTO_AUDIO_ROOT", "")).strip()
        if not audio_root:
            audio_root = str(project_root / "data" / "youtube_audio")
        return cls(
            enabled=_env_bool(source, "YOUTUBE_AUTO_ENABLED", True),
            mode=mode,
            historical_days=_env_int(
                source, "YOUTUBE_AUTO_HISTORICAL_DAYS", 7, minimum=1, maximum=90
            ),
            incremental_overlap_hours=_env_float(
                source, "YOUTUBE_AUTO_INCREMENTAL_OVERLAP_HOURS", 6.0,
                minimum=0.0, maximum=168.0,
            ),
            max_keywords_per_run=_env_int(
                source, "YOUTUBE_AUTO_MAX_KEYWORDS", 8, minimum=1, maximum=50
            ),
            max_extracted_keywords=_env_int(
                source, "YOUTUBE_AUTO_MAX_EXTRACTED_KEYWORDS", 40, minimum=0, maximum=500
            ),
            keyword_cooldown_hours=_env_float(
                source, "YOUTUBE_AUTO_KEYWORD_COOLDOWN_HOURS", 12.0,
                minimum=0.0, maximum=24 * 30,
            ),
            article_lookback_days=_env_int(
                source, "YOUTUBE_AUTO_ARTICLE_LOOKBACK_DAYS", 2, minimum=1, maximum=90
            ),
            min_entity_frequency=_env_int(
                source, "YOUTUBE_AUTO_MIN_ENTITY_FREQUENCY", 2, minimum=1, maximum=100
            ),
            max_api_requests_per_run=_env_int(
                source, "YOUTUBE_AUTO_MAX_API_REQUESTS", 20, minimum=1, maximum=200
            ),
            max_results_per_keyword=_env_int(
                source, "YOUTUBE_AUTO_MAX_RESULTS_PER_KEYWORD", 10, minimum=1, maximum=50
            ),
            max_candidates=_env_int(
                source, "YOUTUBE_AUTO_MAX_CANDIDATES", 40, minimum=1, maximum=200
            ),
            max_acquisitions=_env_int(
                source, "YOUTUBE_AUTO_MAX_ACQUISITIONS", 3, minimum=0, maximum=20
            ),
            min_relevance=_env_float(
                source, "YOUTUBE_AUTO_MIN_RELEVANCE", 0.20, minimum=0.0, maximum=1.0
            ),
            max_duration_seconds=_env_int(
                source, "YOUTUBE_AUTO_MAX_DURATION_SECONDS", 1800, minimum=60, maximum=14400
            ),
            max_filesize_mb=_env_int(
                source, "YOUTUBE_AUTO_MAX_FILESIZE_MB", 100, minimum=1, maximum=2048
            ),
            audio_chunk_seconds=_env_int(
                source, "YOUTUBE_AUTO_AUDIO_CHUNK_SECONDS", 540, minimum=60, maximum=1200
            ),
            ffmpeg_timeout_seconds=_env_float(
                source, "YOUTUBE_AUTO_FFMPEG_TIMEOUT_SECONDS", 600.0,
                minimum=30.0, maximum=3600.0,
            ),
            api_timeout_seconds=_env_float(
                source, "YOUTUBE_AUTO_API_TIMEOUT_SECONDS", 20.0,
                minimum=1.0, maximum=120.0,
            ),
            api_retries=_env_int(
                source, "YOUTUBE_AUTO_API_RETRIES", 2, minimum=0, maximum=5
            ),
            acquisition_max_retries=_env_int(
                source, "YOUTUBE_AUTO_ACQUISITION_RETRIES", 1, minimum=0, maximum=3
            ),
            allow_cohere=_env_bool(source, "YOUTUBE_AUTO_ALLOW_COHERE", False),
            allow_local_whisper=_env_bool(source, "YOUTUBE_AUTO_ALLOW_LOCAL_WHISPER", False),
            keep_audio=_env_bool(source, "YOUTUBE_AUTO_KEEP_AUDIO", False),
            channel_feeds_enabled=_env_bool(source, "YOUTUBE_CHANNEL_FEEDS_ENABLED", True),
            channel_feeds_limit_per_tab=_env_int(
                source, "YOUTUBE_CHANNEL_FEEDS_LIMIT", 5, minimum=1, maximum=25
            ),
            channel_feeds_include_shorts=_env_bool(source, "YOUTUBE_CHANNEL_FEEDS_SHORTS", True),
            channel_feeds_include_videos=_env_bool(source, "YOUTUBE_CHANNEL_FEEDS_VIDEOS", True),
            gold_enrichment_enabled=_env_bool(source, "YOUTUBE_GOLD_ENRICHMENT_ENABLED", True),
            acquisition_concurrency=_env_int(
                source, "YOUTUBE_AUTO_CONCURRENCY", 1, minimum=1, maximum=3
            ),
            embedding_batch_size=_env_int(
                source, "YOUTUBE_AUTO_EMBED_BATCH_SIZE", 32, minimum=1, maximum=128
            ),
            region_code=region,
            relevance_language=language,
            freshness_days=_env_int(
                source, "YOUTUBE_AUTO_FRESHNESS_DAYS", 30, minimum=1, maximum=3650
            ),
            cooldown_hours=_env_float(
                source, "YOUTUBE_AUTO_COOLDOWN_HOURS", 24.0, minimum=0.0, maximum=24 * 30
            ),
            retry_backoff_hours=_env_float(
                source, "YOUTUBE_AUTO_RETRY_BACKOFF_HOURS", 24.0,
                minimum=1.0, maximum=24 * 30,
            ),
            max_retry_backoff_hours=_env_float(
                source, "YOUTUBE_AUTO_MAX_RETRY_BACKOFF_HOURS", 168.0,
                minimum=1.0, maximum=24 * 90,
            ),
            approval_ttl_minutes=_env_int(
                source, "YOUTUBE_DISCOVERY_APPROVAL_TTL_MINUTES", 30,
                minimum=1, maximum=1440,
            ),
            audio_root=audio_root,
        )


__all__ = ["AutoCollectionConfig"]
