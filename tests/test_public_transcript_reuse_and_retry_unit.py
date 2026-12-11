"""Unit tests for transcript reuse and bounded acquisition retries."""
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from src.public_transcript_pipeline import (
    retry_state_from_acquisition,
    run_public_acquisition,
)


class ReuseBeforeAcquireTests(unittest.TestCase):
    def test_active_indexed_transcript_is_reused_without_network(self):
        existing = {
            "video_id": "vid-reuse",
            "status": "indexed",
            "reused": True,
            "rag_available": True,
            "transcript_id": 10,
            "source_document_id": 20,
            "article_id": 30,
            "error": "",
        }
        with patch(
            "src.public_transcript_pipeline.find_active_indexed_transcript",
            return_value=existing,
        ), patch(
            "src.public_transcript_pipeline.acquire_public_transcript"
        ) as acquire:
            result = run_public_acquisition(
                "vid-reuse",
                persist=True,
                reuse_existing=True,
            )
        self.assertEqual(result, existing)
        acquire.assert_not_called()

    def test_reuse_can_be_disabled_for_explicit_refresh(self):
        with patch(
            "src.public_transcript_pipeline.find_active_indexed_transcript"
        ) as find_existing, patch(
            "src.public_transcript_pipeline.resolve_video_metadata",
            return_value={"video_id": "vid-refresh"},
        ), patch(
            "src.public_transcript_pipeline.acquire_public_transcript",
            side_effect=RuntimeError("stop after acquisition call"),
        ):
            with self.assertRaises(RuntimeError):
                run_public_acquisition(
                    "vid-refresh",
                    persist=True,
                    reuse_existing=False,
                )
        find_existing.assert_not_called()


class RetryStateTests(unittest.TestCase):
    def test_indexed_transcript_never_retries(self):
        state = retry_state_from_acquisition(
            "indexed",
            [],
            rag_available=True,
        )
        self.assertFalse(state["allowed"])
        self.assertEqual(state["reason"], "already_indexed")

    def test_recent_failure_is_in_cooldown(self):
        now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
        state = retry_state_from_acquisition(
            "rejected",
            [{"finished_at": (now - timedelta(hours=1)).isoformat()}],
            (now - timedelta(hours=1)).isoformat(),
            cooldown_hours=24,
            backoff_hours=24,
            now=now,
        )
        self.assertFalse(state["allowed"])
        self.assertEqual(state["reason"], "cooldown")
        self.assertIsNotNone(state["next_retry_at"])

    def test_elapsed_cooldown_allows_retry(self):
        now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
        state = retry_state_from_acquisition(
            "rejected",
            [{"finished_at": (now - timedelta(hours=30)).isoformat()}],
            (now - timedelta(hours=30)).isoformat(),
            cooldown_hours=24,
            backoff_hours=24,
            now=now,
        )
        self.assertTrue(state["allowed"])
        self.assertEqual(state["reason"], "cooldown_elapsed")

    def test_backoff_grows_with_attempts_and_is_capped(self):
        now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
        attempts = [
            {"finished_at": (now - timedelta(hours=1)).isoformat()},
            {"finished_at": (now - timedelta(hours=2)).isoformat()},
            {"finished_at": (now - timedelta(hours=3)).isoformat()},
        ]
        state = retry_state_from_acquisition(
            "rejected",
            attempts,
            (now - timedelta(hours=1)).isoformat(),
            cooldown_hours=24,
            backoff_hours=24,
            max_backoff_hours=72,
            now=now,
        )
        self.assertFalse(state["allowed"])
        self.assertEqual(state["backoff_hours"], 72)

    def test_no_prior_attempt_is_allowed(self):
        state = retry_state_from_acquisition(
            "transcription_required",
            [],
            None,
            cooldown_hours=24,
            backoff_hours=24,
        )
        self.assertTrue(state["allowed"])
        self.assertEqual(state["reason"], "no_prior_attempt")


if __name__ == "__main__":
    unittest.main()
