import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.youtube_api_metadata import (
    YouTubeConfigurationError,
    collect_channel_metadata,
)


CHANNEL_ID = "UCtestChannel_123"
NOW = datetime(2026, 11, 29, 12, tzinfo=timezone.utc)


class FakeClient:
    def __init__(self, pages=None, videos=None):
        self.pages = pages or []
        self.videos = videos or {}
        self.calls = []
        self.request_count = 0

    def request(self, method, params):
        self.calls.append((method, dict(params)))
        self.request_count += 1
        if method == "channels":
            return {"items": [{"snippet": {"title": "Synthetic Channel"}, "contentDetails": {"relatedPlaylists": {"uploads": "UUtest"}}}]}
        if method == "playlistItems":
            token = params.get("pageToken")
            index = int(token) if token else 0
            return self.pages[index]
        if method == "videos":
            ids = params["id"].split(",")
            return {"items": [self.videos[i] for i in ids if i in self.videos]}
        raise AssertionError(method)


def playlist_item(video_id, published="2026-11-28T10:00:00Z"):
    return {"snippet": {"publishedAt": published}, "contentDetails": {"videoId": video_id, "videoPublishedAt": published}}


def video(video_id):
    return {"id": video_id, "snippet": {
        "channelId": CHANNEL_ID, "channelTitle": "Synthetic Channel",
        "title": "Synthetic title " + video_id, "publishedAt": "2026-11-28T10:00:00Z",
    }, "status": {"privacyStatus": "public"}}


class YouTubeMetadataCollectorTests(unittest.TestCase):
    def test_collects_and_deduplicates_videos_with_one_file_per_channel(self):
        client = FakeClient(
            pages=[{"items": [playlist_item("v1"), playlist_item("v2"), playlist_item("v1")] }],
            videos={"v1": video("v1"), "v2": video("v2")},
        )
        with tempfile.TemporaryDirectory() as temp:
            report = collect_channel_metadata(CHANNEL_ID, client=client, cache_dir=Path(temp), now=NOW)
            saved = json.loads((Path(temp) / f"{CHANNEL_ID}.json").read_text(encoding="utf-8"))
        self.assertEqual(report.unique_videos, 2)
        self.assertEqual(report.duplicates_in_collection, 1)
        self.assertEqual(report.api_requests, 3)
        self.assertEqual(set(saved["videos"]), {"v1", "v2"})
        self.assertEqual(saved["metadata_retention_days"], 30)
        self.assertTrue(all(row["original_url"].startswith("https://www.youtube.com/watch?v=") for row in saved["videos"].values()))

    def test_incremental_poll_stops_at_last_seen_video(self):
        client = FakeClient(pages=[{"items": [playlist_item("new"), playlist_item("old")] }], videos={"new": video("new")})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / f"{CHANNEL_ID}.json"
            path.write_text(json.dumps({"last_seen_video_id": "old", "videos": {}}), encoding="utf-8")
            report = collect_channel_metadata(CHANNEL_ID, client=client, cache_dir=Path(temp), now=NOW)
        self.assertEqual(report.unique_videos, 1)
        self.assertEqual([call[0] for call in client.calls], ["channels", "playlistItems", "videos"])

    def test_expired_api_metadata_is_pruned_after_30_days(self):
        client = FakeClient(pages=[{"items": []}])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / f"{CHANNEL_ID}.json"
            stale = {"video_id": "old", "metadata_refreshed_at": "2026-10-29T11:59:59Z"}
            path.write_text(json.dumps({"videos": {"old": stale}}), encoding="utf-8")
            report = collect_channel_metadata(CHANNEL_ID, client=client, cache_dir=Path(temp), now=NOW)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report.expired_metadata_removed, 1)
        self.assertNotIn("old", saved["videos"])

    def test_unavailable_video_metadata_is_reported_and_not_persisted(self):
        client = FakeClient(pages=[{"items": [playlist_item("private")] }], videos={})
        with tempfile.TemporaryDirectory() as temp:
            report = collect_channel_metadata(CHANNEL_ID, client=client, cache_dir=Path(temp), now=NOW)
            saved = json.loads((Path(temp) / f"{CHANNEL_ID}.json").read_text(encoding="utf-8"))
        self.assertEqual(report.unavailable, 1)
        self.assertNotIn("private", saved["videos"])

    def test_client_rejects_empty_key(self):
        with self.assertRaises(YouTubeConfigurationError):
            from src.youtube_api_metadata import YouTubeDataAPIClient
            YouTubeDataAPIClient("")


if __name__ == "__main__":
    unittest.main()
