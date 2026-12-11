"""Batch discovery helpers for Egypt-focused YouTube news sources.

Publisher-first candidates come from the independently researched CSV inventory.
Video-first candidates come from an explicitly requested YouTube Data API search.
API search results are written to a separate short-lived cache and are never used
for reliability scores, channel rankings, or cross-channel analytics.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from src.youtube_api_metadata import YouTubeDataAPIClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INVENTORY = PROJECT_ROOT / "research" / "youtube_channel_scope" / "candidate_inventory.csv"
DEFAULT_API_DISCOVERY_CACHE = PROJECT_ROOT / "data" / "youtube_api_discovery"
API_DISCOVERY_RETENTION_DAYS = 30
CHANNEL_ID_RE = re.compile(r"^UC[a-zA-Z0-9_-]{22}$")


@dataclass
class SourceCandidate:
    candidate_key: str
    channel_name: str
    channel_id: str = ""
    channel_url: str = ""
    source_type: str = "unknown"
    organization_or_creator: str = ""
    organization_country: str = ""
    language: str = ""
    topic_coverage: str = ""
    geographic_coverage: str = ""
    identity_status: str = "needs_research"
    affiliation_status: str = "not_applicable_or_unknown"
    reliability_status: str = "not_assessed"
    discovered_via: str = "publisher_first_inventory"
    evidence_urls: str = ""
    evidence_notes: str = ""
    review_required: bool = True


def _slug(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")
    return value or "unnamed-source"


def _channel_id_from_url(url: str) -> str:
    if not url:
        return ""
    match = re.search(r"youtube\.com/channel/(UC[a-zA-Z0-9_-]{22})", url)
    return match.group(1) if match else ""


def _source_type(category: str) -> str:
    text = (category or "").lower()
    if "journalist" in text or "reporter" in text:
        return "independent_journalist"
    if "regional" in text or "local" in text:
        return "regional_or_local_source"
    if "newspaper" in text or "publisher" in text or "digital-native" in text:
        return "publisher_or_digital_media"
    if "broadcaster" in text or "tv" in text:
        return "broadcaster"
    if "agency" in text:
        return "news_agency"
    if "individual" in text or "creator" in text:
        return "independent_creator"
    return "other_news_source"


def load_publisher_first_inventory(path: Path = DEFAULT_INVENTORY) -> list[SourceCandidate]:
    """Normalize existing independent research; do not infer ownership or approval."""
    candidates: dict[str, SourceCandidate] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = (row.get("Candidate") or "").strip()
            if not name:
                continue
            url = (row.get("YouTube channel URL") or "").strip()
            channel_id = (row.get("Channel ID") or "").strip() or _channel_id_from_url(url)
            key = f"youtube:{channel_id}" if channel_id else f"name:{_slug(name)}"
            evidence = (row.get("Evidence / source URLs") or "").strip()
            caveat = (row.get("Verification status / caveat") or "").strip()
            ownership = (row.get("Ownership classification") or "").strip().lower()
            affiliation = "reported_not_verified" if "reported" in ownership or "organization named" in ownership else "unknown"
            candidate = SourceCandidate(
                candidate_key=key,
                channel_name=name,
                channel_id=channel_id,
                channel_url=url,
                source_type=_source_type(row.get("Category", "")),
                organization_or_creator=(row.get("Organization country / parent (evidence status)") or "").strip(),
                organization_country=(row.get("Organization country / parent (evidence status)") or "").split(" / ", 1)[0].strip(),
                language=(row.get("Language") or "").strip(),
                topic_coverage=(row.get("Main topics (scope-level; confirm per channel)") or "").strip(),
                geographic_coverage=(row.get("Geographic reporting coverage") or "").strip(),
                identity_status="candidate_id_present_unverified" if channel_id else "channel_id_missing",
                affiliation_status=affiliation,
                reliability_status="not_assessed",
                discovered_via="publisher_first_inventory",
                evidence_urls=evidence,
                evidence_notes=caveat,
                review_required=True,
            )
            # Merge duplicate candidate rows conservatively. Never merge different IDs
            # merely because their display names resemble one another.
            existing = candidates.get(key)
            if existing:
                if not existing.channel_url and candidate.channel_url:
                    existing.channel_url = candidate.channel_url
                if candidate.evidence_urls and candidate.evidence_urls not in existing.evidence_urls:
                    existing.evidence_urls = "; ".join(filter(None, [existing.evidence_urls, candidate.evidence_urls]))
                if candidate.evidence_notes and candidate.evidence_notes not in existing.evidence_notes:
                    existing.evidence_notes = "; ".join(filter(None, [existing.evidence_notes, candidate.evidence_notes]))
            else:
                candidates[key] = candidate
    return sorted(candidates.values(), key=lambda item: item.channel_name.casefold())


def search_videos_for_source_leads(
    client: YouTubeDataAPIClient,
    query: str,
    *,
    max_results: int = 50,
    region_code: str = "EG",
    relevance_language: str = "ar",
    published_after: str | None = None,
    published_before: str | None = None,
) -> dict[str, Any]:
    """One explicit video-first search page; API results are discovery leads only."""
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if not 1 <= max_results <= 50:
        raise ValueError("max_results must be between 1 and 50")
    params: dict[str, Any] = {
        "part": "snippet",
        "type": "video",
        "q": query.strip(),
        "maxResults": max_results,
        "regionCode": region_code,
        "relevanceLanguage": relevance_language,
    }
    if published_after:
        params["publishedAfter"] = published_after
    if published_before:
        params["publishedBefore"] = published_before
    response = client.request("search", params)
    observed = datetime.now(timezone.utc)
    videos: list[dict[str, str]] = []
    for item in response.get("items") or []:
        snippet = item.get("snippet") or {}
        ids = item.get("id") or {}
        video_id = str(ids.get("videoId") or "")
        channel_id = str(snippet.get("channelId") or "")
        if not video_id or not channel_id:
            continue
        videos.append({
            "video_id": video_id,
            "video_title": str(snippet.get("title") or ""),
            "description": str(snippet.get("description") or ""),
            "published_at": str(snippet.get("publishedAt") or ""),
            "channel_id": channel_id,
            "channel_title": str(snippet.get("channelTitle") or ""),
        })
    return {
        "source": "youtube_data_api_search_discovery",
        "query": query.strip(),
        "region_code": region_code,
        "relevance_language": relevance_language,
        "published_after": published_after,
        "published_before": published_before,
        "observed_at": observed.isoformat(),
        "expires_at": (observed + timedelta(days=API_DISCOVERY_RETENTION_DAYS)).isoformat(),
        "api_requests": client.request_count,
        "videos": videos,
        "notice": "Raw discovery leads only. Do not derive channel rankings, scores, cross-owner metrics, or combined analytics from API data.",
    }


def write_api_discovery_cache(result: dict[str, Any], cache_dir: Path = DEFAULT_API_DISCOVERY_CACHE) -> Path:
    """Persist API search output separately with a 30-day expiry timestamp."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = cache_dir / f"search_{_slug(result.get('query', 'query'))}_{stamp}.json"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


def purge_expired_api_discovery_cache(cache_dir: Path = DEFAULT_API_DISCOVERY_CACHE, *, now: datetime | None = None) -> int:
    """Delete expired API search caches; malformed files are left for inspection."""
    root = Path(cache_dir)
    if not root.exists():
        return 0
    current = now or datetime.now(timezone.utc)
    removed = 0
    for path in root.glob("search_*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            expiry = datetime.fromisoformat(str(data["expires_at"]).replace("Z", "+00:00"))
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            if current >= expiry:
                path.unlink()
                removed += 1
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return removed


def write_research_inventory(candidates: Iterable[SourceCandidate], output_path: Path) -> Path:
    """Write only independently researched candidate records, not API search data."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(item) for item in candidates]
    fieldnames = list(SourceCandidate.__dataclass_fields__)
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path
