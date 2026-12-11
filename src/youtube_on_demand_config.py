"""Configuration for bounded on-demand YouTube discovery.

Discovery is disabled by default. Enable it explicitly with
``YOUTUBE_ON_DEMAND_ENABLED=true`` after reviewing quota and acquisition limits.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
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


def _env_int(env: Mapping[str, str], name: str, default: int, *, minimum: int, maximum: int) -> int:
    try:
        value = int(str(env.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def _env_float(env: Mapping[str, str], name: str, default: float, *, minimum: float, maximum: float) -> float:
    try:
        value = float(str(env.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class OnDemandDiscoveryConfig:
    enabled: bool = False
    max_queries: int = 2
    max_results_per_query: int = 10
    max_candidates: int = 10
    max_acquisitions: int = 2
    min_relevance: float = 0.18
    cooldown_hours: float = 24.0
    retry_backoff_hours: float = 24.0
    max_retry_backoff_hours: float = 168.0
    api_timeout_seconds: float = 20.0
    api_retries: int = 1
    acquisition_max_retries: int = 0
    allow_cohere: bool = False
    freshness_days: int = 365
    cache_ttl_minutes: int = 30
    max_suggestions: int = 5
    metadata_cache_fallback: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "OnDemandDiscoveryConfig":
        if env is None:
            # Direct CLI/test callers may not have constructed the API app yet.
            # Load the project .env so the same bounded discovery settings apply.
            try:
                from src.db_loader import _load_env_file

                _load_env_file()
            except Exception:
                pass
        source = env if env is not None else os.environ
        return cls(
            enabled=_env_bool(source, "YOUTUBE_ON_DEMAND_ENABLED", False),
            max_queries=_env_int(source, "YOUTUBE_DISCOVERY_MAX_QUERIES", 2, minimum=1, maximum=5),
            max_results_per_query=_env_int(
                source, "YOUTUBE_DISCOVERY_MAX_RESULTS_PER_QUERY", 10, minimum=1, maximum=50
            ),
            max_candidates=_env_int(
                source, "YOUTUBE_DISCOVERY_MAX_CANDIDATES", 10, minimum=1, maximum=50
            ),
            max_acquisitions=_env_int(
                source, "YOUTUBE_DISCOVERY_MAX_ACQUISITIONS", 2, minimum=0, maximum=5
            ),
            min_relevance=_env_float(
                source, "YOUTUBE_DISCOVERY_MIN_RELEVANCE", 0.18, minimum=0.0, maximum=1.0
            ),
            cooldown_hours=_env_float(
                source, "YOUTUBE_DISCOVERY_COOLDOWN_HOURS", 24.0, minimum=0.0, maximum=24 * 30
            ),
            retry_backoff_hours=_env_float(
                source, "YOUTUBE_DISCOVERY_RETRY_BACKOFF_HOURS", 24.0, minimum=1.0, maximum=24 * 30
            ),
            max_retry_backoff_hours=_env_float(
                source, "YOUTUBE_DISCOVERY_MAX_RETRY_BACKOFF_HOURS", 168.0,
                minimum=1.0, maximum=24 * 90,
            ),
            api_timeout_seconds=_env_float(
                source, "YOUTUBE_DISCOVERY_API_TIMEOUT_SECONDS", 20.0, minimum=1.0, maximum=120.0
            ),
            api_retries=_env_int(
                source, "YOUTUBE_DISCOVERY_API_RETRIES", 1, minimum=0, maximum=5
            ),
            acquisition_max_retries=_env_int(
                source, "YOUTUBE_DISCOVERY_ACQUISITION_MAX_RETRIES", 0, minimum=0, maximum=3
            ),
            allow_cohere=_env_bool(source, "YOUTUBE_DISCOVERY_ALLOW_COHERE", False),
            freshness_days=_env_int(
                source, "YOUTUBE_DISCOVERY_FRESHNESS_DAYS", 365, minimum=1, maximum=3650
            ),
            cache_ttl_minutes=_env_int(
                source, "YOUTUBE_DISCOVERY_CACHE_TTL_MINUTES", 30, minimum=1, maximum=1440
            ),
            max_suggestions=_env_int(
                source, "YOUTUBE_DISCOVERY_MAX_SUGGESTIONS", 5, minimum=0, maximum=10
            ),
            metadata_cache_fallback=_env_bool(
                source, "YOUTUBE_DISCOVERY_METADATA_CACHE_FALLBACK", True
            ),
        )

    @property
    def acquisition_enabled(self) -> bool:
        return self.enabled and self.max_acquisitions > 0


__all__ = ["OnDemandDiscoveryConfig"]
