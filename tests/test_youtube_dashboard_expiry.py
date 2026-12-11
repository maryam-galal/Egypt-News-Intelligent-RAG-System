"""Read-only expiry display for YouTube consent approvals."""
from datetime import datetime, timedelta, timezone
import unittest

from src.youtube_dashboard import _mark_approval_expiry


class ApprovalExpiryDisplayTests(unittest.TestCase):
    def test_expired_pending_approval_is_marked_without_rewriting_status(self):
        now = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
        approvals = [
            {
                "id": 1,
                "status": "pending",
                "expires_at": now - timedelta(minutes=5),
            }
        ]

        result = _mark_approval_expiry(approvals, now=now)

        self.assertEqual(result[0]["status"], "pending")
        self.assertEqual(result[0]["display_status"], "expired")
        self.assertTrue(result[0]["expired"])

    def test_active_pending_approval_remains_pending(self):
        now = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
        approvals = [
            {
                "id": 2,
                "status": "pending",
                "expires_at": now + timedelta(minutes=20),
            }
        ]

        result = _mark_approval_expiry(approvals, now=now)

        self.assertEqual(result[0]["display_status"], "pending")
        self.assertFalse(result[0]["expired"])

    def test_completed_approval_is_not_marked_expired(self):
        now = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
        approvals = [
            {
                "id": 3,
                "status": "completed",
                "expires_at": now - timedelta(days=1),
            }
        ]

        result = _mark_approval_expiry(approvals, now=now)

        self.assertEqual(result[0]["display_status"], "completed")
        self.assertFalse(result[0]["expired"])

    def test_naive_expiry_is_interpreted_as_utc(self):
        now = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
        approvals = [
            {
                "id": 4,
                "status": "pending",
                "expires_at": datetime(2026, 12, 6, 7, 59),
            }
        ]

        result = _mark_approval_expiry(approvals, now=now)

        self.assertEqual(result[0]["display_status"], "expired")


if __name__ == "__main__":
    unittest.main()
