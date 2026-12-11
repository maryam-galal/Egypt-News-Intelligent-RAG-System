"""Zero-quota YouTube channel /shorts and /videos feed discovery.

Polls curated Egyptian news channels using yt-dlp's flat-playlist extraction
(without consuming YouTube Data API v3 quota). Discovered items are ONLY
registered as metadata candidates for the transcript-only acquisition pipeline:
titles and descriptions are never stored or retrieved as factual RAG evidence.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

from src.url_safety import UnsafeURLError, validate_public_http_url

logger = logging.getLogger("egypt_news.youtube_channel_feeds")

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_YYYYMMDD_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")

# Curated official Egyptian news YouTube channels (public /shorts + /videos feeds).
DEFAULT_EGYPTIAN_NEWS_CHANNELS: tuple[dict[str, str], ...] = (
    {"name": "القاهرة الإخبارية", "handle": "@AlQaheraNewsTV"},
    {"name": "إكسترا نيوز", "handle": "@eXtranewsTV"},
    {"name": "اليوم السابع", "handle": "@youm7"},
    {"name": "مصراوي", "handle": "@Masrawy"},
    {"name": "صدى البلد", "handle": "@SadaElbaladTV"},
    {"name": "قناة DMC", "handle": "@dmctv"},
    {"name": "قناة ON", "handle": "@ONTVEgypt"},
    {"name": "قناة CBC", "handle": "@CBCEgypt"},
)


def _normalize_handle(handle: str) -> str:
    clean = str(handle or "").strip().lstrip("/")
    if not clean:
        return ""
    if clean.startswith("http://") or clean.startswith("https://"):
        return clean.rstrip("/")
    if not clean.startswith("@"):
        clean = f"@{clean}"
    return f"https://www.youtube.com/{clean}"


def build_channel_feed_url(handle: str, tab: str) -> str:
    """Return a validated public YouTube channel /shorts or /videos URL."""
    clean_tab = str(tab or "videos").strip().lower()
    if clean_tab not in {"shorts", "videos"}:
        raise ValueError(f"Unsupported YouTube channel tab: {tab}")
    base = _normalize_handle(handle)
    if not base:
        raise ValueError("Channel handle must not be empty")
    url = f"{base}/{clean_tab}"
    return validate_public_http_url(
        url,
        allowed_domains=("youtube.com",),
        allow_subdomains=True,
        resolve_dns=False,
    )


def _parse_entry_published_at(entry: Mapping[str, Any]) -> str:
    timestamp = entry.get("timestamp") or entry.get("release_timestamp")
    if isinstance(timestamp, (int, float)) and timestamp > 0:
        return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat()
    upload_date = str(entry.get("upload_date") or "").strip()
    match = _YYYYMMDD_RE.match(upload_date)
    if match:
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        return datetime(y, m, d, tzinfo=timezone.utc).isoformat()
    return ""


def _default_flat_extractor(
    feed_url: str,
    *,
    limit: int,
    timeout_seconds: float,
) -> list[dict[str, Any]]:
    """Fetch flat playlist entries using yt-dlp without downloading media."""
    from yt_dlp import YoutubeDL  # type: ignore

    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
        "playlistend": max(1, int(limit)),
        "socket_timeout": max(5, int(timeout_seconds)),
        "ignoreerrors": True,
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(feed_url, download=False) or {}
    entries = info.get("entries") or []
    return [dict(item) for item in entries if isinstance(item, Mapping)]


def poll_channel_feeds(
    channels: Sequence[Mapping[str, str]] | None = None,
    *,
    limit_per_tab: int = 5,
    include_shorts: bool = True,
    include_videos: bool = True,
    max_total_candidates: int = 40,
    timeout_seconds: float = 20.0,
    extractor: Callable[..., Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Poll curated Egyptian news channel /shorts and /videos tabs with zero API quota.

    Returns candidate dicts compatible with ``youtube_discovery_candidates`` registration.
    """
    channel_list = list(channels if channels is not None else DEFAULT_EGYPTIAN_NEWS_CHANNELS)
    tabs: list[str] = []
    if include_shorts:
        tabs.append("shorts")
    if include_videos:
        tabs.append("videos")
    if not tabs or limit_per_tab <= 0 or max_total_candidates <= 0:
        return {"videos": [], "channels_polled": 0, "tabs_polled": 0, "errors": []}

    fetch_fn = extractor or _default_flat_extractor
    seen_ids: set[str] = set()
    videos: list[dict[str, Any]] = []
    errors: list[str] = []
    tabs_polled = 0

    for channel in channel_list:
        if len(videos) >= max_total_candidates:
            break
        channel_name = str(channel.get("name") or channel.get("handle") or "").strip()
        handle = str(channel.get("handle") or channel.get("url") or "").strip()
        if not handle:
            continue

        for tab in tabs:
            if len(videos) >= max_total_candidates:
                break
            try:
                feed_url = build_channel_feed_url(handle, tab)
            except (UnsafeURLError, ValueError) as exc:
                errors.append(f"{channel_name}/{tab}: {exc}")
                continue

            tabs_polled += 1
            try:
                entries = fetch_fn(
                    feed_url,
                    limit=limit_per_tab,
                    timeout_seconds=timeout_seconds,
                )
            except Exception as exc:
                msg = f"{channel_name}/{tab}: {type(exc).__name__}: {exc}"
                errors.append(msg[:400])
                logger.warning("Channel feed poll failed (%s): %s", feed_url, exc)
                continue

            for entry in entries or []:
                if len(videos) >= max_total_candidates:
                    break
                video_id = str(entry.get("id") or "").strip()
                if not _VIDEO_ID_RE.match(video_id) or video_id in seen_ids:
                    continue
                seen_ids.add(video_id)

                title = str(entry.get("title") or "").strip()
                duration_raw = entry.get("duration")
                duration_seconds: int | None = None
                if isinstance(duration_raw, (int, float)) and duration_raw > 0:
                    duration_seconds = int(duration_raw)

                is_short = (
                    tab == "shorts"
                    or "/shorts/" in str(entry.get("url") or "").lower()
                    or (duration_seconds is not None and 0 < duration_seconds <= 75)
                )
                video_type = "short" if is_short else "video"
                video_url = (
                    f"https://www.youtube.com/shorts/{video_id}"
                    if is_short
                    else f"https://www.youtube.com/watch?v={video_id}"
                )
                has_arabic = bool(_ARABIC_RE.search(title or channel_name))
                videos.append(
                    {
                        "video_id": video_id,
                        "video_title": title,
                        "title": title,
                        "description": str(entry.get("description") or "").strip(),
                        "channel_id": str(entry.get("channel_id") or "").strip(),
                        "channel_title": str(entry.get("channel") or entry.get("uploader") or channel_name).strip(),
                        "published_at": _parse_entry_published_at(entry),
                        "video_url": video_url,
                        "video_type": video_type,
                        "duration_seconds": duration_seconds,
                        "thumbnail_url": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
                        "discovery_source": "channel_feed_ytdlp",
                        "channel_feed_tab": tab,
                        "channel_feed_relevance": 0.78 if has_arabic else 0.45,
                    }
                )

    return {
        "videos": videos,
        "channels_polled": len(channel_list),
        "tabs_polled": tabs_polled,
        "errors": errors,
    }


__all__ = [
    "DEFAULT_EGYPTIAN_NEWS_CHANNELS",
    "build_channel_feed_url",
    "poll_channel_feeds",
]
