from __future__ import annotations

import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

from src.youtube_source_discovery import (
    load_publisher_first_inventory,
    purge_expired_api_discovery_cache,
    search_videos_for_source_leads,
    write_api_discovery_cache,
    write_research_inventory,
)


class YouTubeSourceDiscoveryTests(unittest.TestCase):
    def test_inventory_normalizes_existing_candidates_without_approving(self):
        candidates = load_publisher_first_inventory()
        self.assertGreaterEqual(len(candidates), 50)
        bbc = next(item for item in candidates if item.channel_name == "BBC News عربي")
        self.assertEqual(bbc.channel_id, "UCelk6aHijZq-GJBBB9YpReA")
        self.assertEqual(bbc.identity_status, "candidate_id_present_unverified")
        self.assertTrue(bbc.review_required)
        self.assertEqual(bbc.reliability_status, "not_assessed")

    def test_same_channel_id_deduplicates_but_different_ids_do_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "candidates.csv"
            fields = ["Candidate", "YouTube channel URL", "Channel ID", "Category", "Organization country / parent (evidence status)", "Language", "Main topics (scope-level; confirm per channel)", "Geographic reporting coverage", "Ownership classification", "Evidence / source URLs", "Verification status / caveat"]
            rows = [
                {"Candidate":"Alias A", "Channel ID":"UC"+"a"*22, "Candidate":"Alias A"},
                {"Candidate":"Alias B", "Channel ID":"UC"+"a"*22},
                {"Candidate":"Alias C", "Channel ID":"UC"+"b"*22},
            ]
            with p.open("w", encoding="utf-8", newline="") as f:
                w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
            candidates = load_publisher_first_inventory(p)
            self.assertEqual(len(candidates), 2)

    def test_video_search_is_one_search_list_request_and_extracts_channels(self):
        client = Mock()
        client.request_count = 1
        client.request.return_value = {"items": [
            {"id":{"videoId":"v1"},"snippet":{"channelId":"UC"+"a"*22,"channelTitle":"Local News","title":"Story","publishedAt":"2026-11-28T10:00:00Z"}},
            {"id":{"videoId":"v2"},"snippet":{"channelId":"UC"+"a"*22,"channelTitle":"Local News","title":"Another story","publishedAt":"2026-11-28T11:00:00Z"}},
        ]}
        result = search_videos_for_source_leads(client, "أخبار مصر", max_results=10)
        client.request.assert_called_once()
        self.assertEqual(len(result["videos"]), 2)
        self.assertIn("Do not derive channel rankings", result["notice"])

    def test_api_cache_expiry_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            now = datetime(2026, 11, 29, tzinfo=timezone.utc)
            expired = {"query":"old", "expires_at":(now-timedelta(seconds=1)).isoformat()}
            fresh = {"query":"fresh", "expires_at":(now+timedelta(days=1)).isoformat()}
            (Path(tmp)/"search_old.json").write_text(json.dumps(expired),encoding="utf-8")
            (Path(tmp)/"search_fresh.json").write_text(json.dumps(fresh),encoding="utf-8")
            self.assertEqual(purge_expired_api_discovery_cache(tmp, now=now), 1)
            self.assertFalse((Path(tmp)/"search_old.json").exists())
            self.assertTrue((Path(tmp)/"search_fresh.json").exists())

    def test_research_inventory_writer_outputs_expected_fields(self):
        candidates = load_publisher_first_inventory()
        with tempfile.TemporaryDirectory() as tmp:
            out = write_research_inventory(candidates, Path(tmp)/"inventory.csv")
            with out.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(candidates))
            self.assertIn("affiliation_status", rows[0])
            self.assertIn("reliability_status", rows[0])


if __name__ == "__main__":
    unittest.main()
