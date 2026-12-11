import unittest
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from src.query_router import _resolve_temporal_filter, route_query_fast_path


class TemporalFilterTests(unittest.TestCase):
    def test_today_and_yesterday_are_cairo_calendar_dates(self):
        today = date(2026, 11, 29)
        self.assertEqual(_resolve_temporal_filter("today", today=today)["target_date"], "2026-11-29")
        self.assertEqual(_resolve_temporal_filter("yesterday", today=today)["target_date"], "2026-11-28")

    def test_last_seven_days_is_inclusive_of_today(self):
        resolved = _resolve_temporal_filter("reports in the last 7 days", today=date(2026, 11, 29))
        self.assertEqual((resolved["date_from"], resolved["date_to"]), ("2026-11-23", "2026-11-29"))

    def test_last_thirty_days(self):
        resolved = _resolve_temporal_filter("last 30 days", today=date(2026, 11, 29))
        self.assertEqual((resolved["date_from"], resolved["date_to"]), ("2026-10-31", "2026-11-29"))

    def test_iso_date_and_range(self):
        self.assertEqual(_resolve_temporal_filter("news 2026-03-04")["target_date"], "2026-03-04")
        resolved = _resolve_temporal_filter("news 2026-03-04 to 2026-03-08")
        self.assertEqual((resolved["date_from"], resolved["date_to"]), ("2026-03-04", "2026-03-08"))

    def test_date_dimension_is_not_interchanged(self):
        self.assertEqual(_resolve_temporal_filter("event date today", today=date(2026, 11, 29))["date_basis"], "event_date")
        self.assertEqual(_resolve_temporal_filter("discussion date today", today=date(2026, 11, 29))["date_basis"], "discussion_date")
        self.assertEqual(_resolve_temporal_filter("published today", today=date(2026, 11, 29))["date_basis"], "published_at")

    def test_unspecified_date_means_archive_not_recent_default(self):
        resolved = _resolve_temporal_filter("What happened in Egypt?")
        self.assertIsNone(resolved["date_from"])
        self.assertIsNone(resolved["date_to"])

    def test_router_carries_range_into_retrieval_contract(self):
        routed = route_query_fast_path("news about water in the last 7 days")
        self.assertIsNotNone(routed)
        today = datetime.now(ZoneInfo("Africa/Cairo")).date()
        self.assertEqual(
            (routed.date_from, routed.date_to),
            ((today - timedelta(days=6)).isoformat(), today.isoformat()),
        )


if __name__ == "__main__":
    unittest.main()
