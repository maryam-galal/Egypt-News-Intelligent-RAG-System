"""Search cached YouTube video metadata. Never treats titles as transcript evidence."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "youtube_api_metadata"

STOPWORDS = {
    "ما", "ماذا", "متى", "اين", "كيف", "هل", "من", "عن", "في", "على",
    "الى", "إلى", "مع", "مصر", "المصرية", "المصري", "اليوم", "أمس",
    "امس", "آخر", "اخر", "اهم", "أهم", "ابرز", "أبرز", "اخبار", "أخبار",
    "خبر", "جديد", "جديدة", "حول", "هذا", "هذه", "ذلك", "هناك",
    "the", "a", "an", "of", "in", "on", "for", "and", "to",
}

def normalize(value: str) -> str:
    value = str(value or "").lower()
    value = re.sub(r"[\u064B-\u065F\u0670]", "", value)
    value = value.translate(str.maketrans({
        "أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه",
    }))
    value = re.sub(r"[^\w\s]", " ", value)
    return " ".join(value.split())

def search_cached_youtube_metadata(query: str, limit: int = 5) -> list[dict]:
    normalized_query = normalize(query)
    query_tokens = {
        token for token in normalized_query.split()
        if len(token) > 1 and token not in STOPWORDS
    }
    if not query_tokens:
        return []

    now = datetime.now(timezone.utc)
    matches = []

    for cache_path in CACHE_DIR.glob("*.json"):
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8-sig"))
            videos = cache.get("videos", {})
            if not isinstance(videos, dict):
                continue

            for video in videos.values():
                if not isinstance(video, dict):
                    continue

                # Ignore expired or unverifiable-retention records.
                expires_at = video.get("expires_at")
                if not expires_at:
                    continue
                try:
                    expiry = datetime.fromisoformat(
                        expires_at.replace("Z", "+00:00")
                    )
                    if expiry.tzinfo is None:
                        expiry = expiry.replace(tzinfo=timezone.utc)
                    if expiry <= now:
                        continue
                except (TypeError, ValueError):
                    continue

                title = str(video.get("title") or "").strip()
                if not title:
                    continue

                normalized_title = normalize(title)
                title_tokens = set(normalized_title.split())

                score = 0
                matched = []
                for token in query_tokens:
                    if token in title_tokens:
                        score += 3
                        matched.append(token)
                    elif any(
                        len(word) >= 3 and (token in word or word in token)
                        for word in title_tokens
                    ):
                        score += 1
                        matched.append(token)

                if normalized_query and normalized_query in normalized_title:
                    score += 2

                if score <= 0:
                    continue

                matches.append({
                    "video_id": video.get("video_id"),
                    "title": title,
                    "channel_title": video.get("channel_title") or cache.get("channel_title") or "YouTube",
                    "published_at": video.get("published_at"),
                    "url": video.get("original_url"),
                    "match_score": score,
                    "result_type": "metadata_only",
                    "notice": "نتيجة مطابقة لعنوان الفيديو وبياناته الوصفية فقط؛ ليست نصًا مفرغًا أو دليلًا على محتوى الفيديو.",
                })

        except (OSError, json.JSONDecodeError):
            continue

    matches.sort(
        key=lambda item: (
            item["match_score"],
            item.get("published_at") or "",
        ),
        reverse=True,
    )

    # Avoid duplicate video IDs across cache files.
    unique = []
    seen = set()
    for item in matches:
        video_id = item.get("video_id")
        if not video_id or video_id in seen:
            continue
        seen.add(video_id)
        unique.append(item)
        if len(unique) >= max(1, min(limit, 10)):
            break

    return unique
