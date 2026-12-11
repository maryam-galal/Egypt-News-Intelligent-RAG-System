"""YouTube Data API metadata-only collection with per-channel 30-day retention.

This module does not retrieve captions, video/audio, transcripts, or perform AI
processing. Metadata is stored separately in one JSON cache per channel.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "youtube_api_metadata"
API_ROOT = "https://www.googleapis.com/youtube/v3"
METADATA_RETENTION = timedelta(days=30)


class YouTubeConfigurationError(RuntimeError):
    pass


class YouTubeApiError(RuntimeError):
    def __init__(self, method: str, reason: str):
        self.method = method
        self.reason = reason
        super().__init__(f"YouTube API {method} request failed: {reason}")


def _load_api_key_from_local_config() -> str:
    """Use only YOUTUBE_API_KEY; read only that entry from .env as fallback."""
    value = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if value:
        return value
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        with env_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                name, separator, raw_value = stripped.partition("=")
                if separator and name.strip() == "YOUTUBE_API_KEY":
                    value = raw_value.strip().strip('"').strip("'")
                    if value:
                        os.environ["YOUTUBE_API_KEY"] = value
                        return value
                    break
    raise YouTubeConfigurationError(
        "YOUTUBE_API_KEY is missing. Set it in the process environment or the local .env file."
    )


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_api_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


@dataclass
class CollectionReport:
    channel_id: str
    channel_title: str = ""
    uploads_playlist_id: str = ""
    api_requests: int = 0
    discovered_playlist_items: int = 0
    unique_videos: int = 0
    duplicates_in_collection: int = 0
    already_known: int = 0
    unavailable: int = 0
    expired_metadata_removed: int = 0
    stored_videos: int = 0
    pages_read: int = 0
    failures: list[dict[str, str]] | None = None
    videos: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self.failures = self.failures or []
        self.videos = self.videos or []

    @property
    def quota_units_estimate(self) -> int:
        # channels.list, playlistItems.list, and videos.list are 1 unit per call.
        return self.api_requests

    def as_dict(self) -> dict[str, Any]:
        return {
            "channel_id": self.channel_id,
            "channel_title": self.channel_title,
            "uploads_playlist_id": self.uploads_playlist_id,
            "api_requests": self.api_requests,
            "estimated_quota_units": self.quota_units_estimate,
            "discovered_playlist_items": self.discovered_playlist_items,
            "unique_videos": self.unique_videos,
            "duplicates_in_collection": self.duplicates_in_collection,
            "duplicates": self.duplicates_in_collection + self.already_known,
            "already_known": self.already_known,
            "unavailable": self.unavailable,
            "expired_metadata_removed": self.expired_metadata_removed,
            "stored_videos": self.stored_videos,
            "pages_read": self.pages_read,
            "failures": self.failures,
            "videos": self.videos,
        }


class YouTubeDataAPIClient:
    def __init__(self, api_key: str, *, timeout: float = 20.0, retries: int = 2):
        if not api_key or not api_key.strip():
            raise YouTubeConfigurationError("YOUTUBE_API_KEY is missing from the process environment.")
        self._api_key = api_key.strip()
        self.timeout = timeout
        self.retries = max(0, retries)
        self.request_count = 0

    @classmethod
    def from_local_config(cls) -> "YouTubeDataAPIClient":
        return cls(_load_api_key_from_local_config())

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        query = dict(params)
        query["key"] = self._api_key
        url = f"{API_ROOT}/{method}?{urlencode(query, doseq=True)}"
        request = Request(url, headers={"Accept": "application/json", "User-Agent": "EgyptNewsMetadataCollector/1.0"})
        last_error = "request_error"
        for attempt in range(self.retries + 1):
            self.request_count += 1
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if not isinstance(payload, dict):
                    raise YouTubeApiError(method, "invalid_json_response")
                return payload
            except HTTPError as exc:
                last_error = f"http_{exc.code}"
                try:
                    payload = json.loads(exc.read().decode("utf-8"))
                    errors = payload.get("error", {}).get("errors") or []
                    if errors and errors[0].get("reason"):
                        last_error = str(errors[0]["reason"])[:80]
                except Exception:
                    pass
                if exc.code < 500 and exc.code != 429:
                    break
            except URLError as exc:
                last_error = type(exc.reason).__name__
            except YouTubeApiError:
                raise
            except Exception as exc:
                last_error = type(exc).__name__
            if attempt < self.retries:
                time.sleep(min(2 ** attempt, 4))
        raise YouTubeApiError(method, last_error)


def _cache_path(cache_dir: Path, channel_id: str) -> Path:
    # Channel IDs contain only URL-safe identifier characters; reject path input.
    if not channel_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in channel_id):
        raise ValueError("channel_id contains invalid characters")
    return cache_dir / f"{channel_id}.json"


def _read_cache(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError):
        raise ValueError(f"Metadata cache is unreadable: {path.name}")


def _write_cache_atomically(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as stream:
            temp_name = stream.name
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def _metadata_from_video(video: dict[str, Any], refreshed_at: str) -> dict[str, Any]:
    snippet = video.get("snippet") or {}
    video_id = str(video.get("id") or "")
    return {
        "video_id": video_id,
        "channel_id": snippet.get("channelId"),
        "channel_title": snippet.get("channelTitle"),
        "title": snippet.get("title"),
        "published_at": snippet.get("publishedAt"),
        "original_url": f"https://www.youtube.com/watch?v={video_id}",
        "metadata_refreshed_at": refreshed_at,
        "expires_at": _iso(_parse_api_datetime(refreshed_at) + METADATA_RETENTION),
    }


def collect_channel_metadata(
    channel_id: str,
    *,
    days: int = 10,
    max_videos: int | None = None,
    refresh_known: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    client: YouTubeDataAPIClient | None = None,
    now: datetime | None = None,
) -> CollectionReport:
    """Collect recent public metadata for one channel; no transcript work occurs."""
    if days < 1:
        raise ValueError("days must be positive")
    if max_videos is not None and max_videos < 1:
        raise ValueError("max_videos must be positive when supplied")
    api = client or YouTubeDataAPIClient.from_local_config()
    report = CollectionReport(channel_id=channel_id)
    path = _cache_path(Path(cache_dir), channel_id)
    previous = _read_cache(path)
    now_utc = (now or _utc_now()).astimezone(timezone.utc)
    prior_videos = previous.get("videos") if isinstance(previous.get("videos"), dict) else {}
    prior_videos = dict(prior_videos)
    keep_videos: dict[str, Any] = {}
    for video_id, metadata in prior_videos.items():
        refreshed = _parse_api_datetime((metadata or {}).get("metadata_refreshed_at"))
        if refreshed and now_utc - refreshed < METADATA_RETENTION:
            keep_videos[str(video_id)] = metadata
        else:
            report.expired_metadata_removed += 1

    # Resolve the channel's upload feed using the supplied registry ID.
    channel_response = api.request("channels", {"part": "snippet,contentDetails", "id": channel_id, "maxResults": 1})
    report.api_requests = api.request_count
    channel_items = channel_response.get("items") or []
    if not channel_items:
        raise YouTubeApiError("channels", "channel_not_found_or_unavailable")
    channel = channel_items[0]
    report.channel_title = str((channel.get("snippet") or {}).get("title") or "")
    report.uploads_playlist_id = str(((channel.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads") or "")
    if not report.uploads_playlist_id:
        raise YouTubeApiError("channels", "uploads_playlist_unavailable")

    cutoff = now_utc - timedelta(days=days)
    last_seen_id = previous.get("last_seen_video_id")
    found_ids: list[str] = []
    seen_ids: set[str] = set()
    page_token: str | None = None
    stop = False
    while not stop and (max_videos is None or len(found_ids) < max_videos):
        params: dict[str, Any] = {"part": "snippet,contentDetails", "playlistId": report.uploads_playlist_id, "maxResults": 50}
        if page_token:
            params["pageToken"] = page_token
        page = api.request("playlistItems", params)
        report.pages_read += 1
        report.api_requests = api.request_count
        page_items = page.get("items") or []
        report.discovered_playlist_items += len(page_items)
        for item in page_items:
            details = item.get("contentDetails") or {}
            snippet = item.get("snippet") or {}
            video_id = str(details.get("videoId") or "")
            if not video_id:
                continue
            if video_id in seen_ids:
                report.duplicates_in_collection += 1
                continue
            seen_ids.add(video_id)
            if last_seen_id and video_id == last_seen_id:
                stop = True
                break
            published = _parse_api_datetime(details.get("videoPublishedAt") or snippet.get("publishedAt"))
            if published and published < cutoff:
                stop = True
                break
            found_ids.append(video_id)
            if max_videos is not None and len(found_ids) >= max_videos:
                break
        if stop or (max_videos is not None and len(found_ids) >= max_videos):
            break
        page_token = page.get("nextPageToken")
        if not page_token:
            break

    # Optionally refresh known IDs in bounded API batches. This is separate from
    # discovery and keeps ordinary polls inexpensive.
    refresh_ids = list(keep_videos) if refresh_known else []
    ids_to_fetch = list(dict.fromkeys(found_ids + refresh_ids))
    returned: dict[str, dict[str, Any]] = {}
    refreshed_at = _iso(now_utc)
    for offset in range(0, len(ids_to_fetch), 50):
        batch = ids_to_fetch[offset:offset + 50]
        response = api.request("videos", {"part": "snippet,status,contentDetails", "id": ",".join(batch), "maxResults": len(batch)})
        report.api_requests = api.request_count
        for video in response.get("items") or []:
            item = _metadata_from_video(video, refreshed_at)
            if item["video_id"]:
                returned[item["video_id"]] = item
    report.unavailable = len(set(ids_to_fetch) - set(returned))
    if report.unavailable:
        report.failures.append({
            "method": "videos.list",
            "reason": "some videos were unavailable or private",
            "count": str(report.unavailable),
        })
    report.already_known = sum(1 for video_id in found_ids if video_id in keep_videos)
    report.unique_videos = len([video_id for video_id in found_ids if video_id in returned])
    for video_id, metadata in returned.items():
        keep_videos[video_id] = metadata
    report.videos = [keep_videos[video_id] for video_id in found_ids if video_id in keep_videos]
    report.stored_videos = len(keep_videos)

    # Commit cursor/cache only after all requests have succeeded.
    cache = {
        "source": "youtube_data_api",
        "channel_id": channel_id,
        "channel_title": report.channel_title,
        "uploads_playlist_id": report.uploads_playlist_id,
        "last_successful_sync_at": refreshed_at,
        "last_seen_video_id": found_ids[0] if found_ids else last_seen_id,
        "metadata_retention_days": 30,
        "videos": keep_videos,
    }
    _write_cache_atomically(path, cache)
    return report
