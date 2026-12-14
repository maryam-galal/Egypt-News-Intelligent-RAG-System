"""Offline unit tests for public Telegram collection.

No network and no database are used: the HTTP fetch is replaced with a fixture
and all persistence helpers are patched.
"""

from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import telegram_collector as tc
from src.documents import (
    DocumentText,
    PermissionOperation,
    SourceDocument,
    SourceType,
    TextProvenance,
    to_legacy_article_input,
)


FIXTURE_PAGE = """
<html><body>
<div class="tgme_widget_message" data-post="youm7official/1001">
  <div class="tgme_widget_message_text js-message_text">
    عاجل: ارتفاع أسعار الذهب في مصر اليوم<br/>
    التفاصيل الكاملة عبر الرابط https://example.com/gold
  </div>
  <time datetime="2026-12-12T09:30:00+00:00"></time>
</div>
<div class="tgme_widget_message" data-post="youm7official/1002">
  <div class="tgme_widget_message_text js-message_text">
    افتتاح مشروع جديد في محافظة القاهرة بحضور المحافظ وعدد من المسؤولين
  </div>
  <time datetime="2026-12-12T10:45:00+00:00"></time>
</div>
<div class="tgme_widget_message" data-post="youm7official/1003">
  <div class="tgme_widget_message_text js-message_text">قصير</div>
  <time datetime="2026-12-12T11:00:00+00:00"></time>
</div>
</body></html>
"""


class _FakeResponse:
    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class TelegramParsingTests(unittest.TestCase):
    def test_clean_text_strips_tags_links_and_blank_lines(self):
        raw = "عاجل: <b>خبر</b><br/><br/>التفاصيل https://example.com/x"
        cleaned = tc._clean_telegram_text(raw)
        self.assertIn("عاجل: خبر", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("<b>", cleaned)
        self.assertNotIn("\n\n", cleaned)

    def test_fetch_returns_newest_first_and_skips_short_posts(self):
        with mock.patch.object(tc.urllib.request, "urlopen", return_value=_FakeResponse(FIXTURE_PAGE)):
            posts = tc.fetch_telegram_channel_posts("youm7official", limit=5)
        self.assertEqual([p["source_item_id"] for p in posts], ["youm7official/1002", "youm7official/1001"])
        self.assertEqual(posts[0]["canonical_url"], "https://t.me/youm7official/1002")
        self.assertEqual(posts[1]["published_at"], datetime(2026, 12, 12, 9, 30, tzinfo=timezone.utc))
        self.assertTrue(posts[1]["title"].startswith("عاجل"))

    def test_fetch_honors_limit(self):
        with mock.patch.object(tc.urllib.request, "urlopen", return_value=_FakeResponse(FIXTURE_PAGE)):
            posts = tc.fetch_telegram_channel_posts("youm7official", limit=1)
        self.assertEqual(len(posts), 1)
        self.assertEqual(posts[0]["source_item_id"], "youm7official/1002")

    def test_fetch_returns_empty_on_network_error(self):
        with mock.patch.object(tc.urllib.request, "urlopen", side_effect=OSError("offline")):
            self.assertEqual(tc.fetch_telegram_channel_posts("youm7official"), [])

    def test_fetch_requires_a_timestamp(self):
        page = """
        <div class="tgme_widget_message" data-post="x/1">
          <div class="tgme_widget_message_text">نص خبر طويل بما يكفي ليتم قبوله في الفحص الأولي</div>
        </div>
        """
        with mock.patch.object(tc.urllib.request, "urlopen", return_value=_FakeResponse(page)):
            self.assertEqual(tc.fetch_telegram_channel_posts("x"), [])


class TelegramIngestionTests(unittest.TestCase):
    def _post(self):
        return {
            "canonical_url": "https://t.me/youm7official/1001",
            "source_item_id": "youm7official/1001",
            "title": "عاجل: ارتفاع أسعار الذهب في مصر اليوم",
            "content_text": "عاجل: ارتفاع أسعار الذهب في مصر اليوم. التفاصيل الكاملة في التقرير.",
            "published_at": datetime(2026, 12, 12, 9, 30, tzinfo=timezone.utc),
            "platform": "telegram",
            "handle": "youm7official",
        }

    def test_ingests_as_telegram_source_document(self):
        fake_cursor = mock.MagicMock()
        fake_cursor.fetchone.return_value = None
        fake_conn = mock.MagicMock()
        fake_conn.cursor.return_value.__enter__.return_value = fake_cursor

        with (
            mock.patch.object(tc, "_upsert_source_document", return_value=501) as upsert_doc,
            mock.patch.object(tc, "_upsert_article", return_value=9001) as upsert_article,
            mock.patch.object(tc, "_replace_entities"),
            mock.patch.object(tc, "_replace_country_impacts"),
            mock.patch.object(tc, "_upsert_event"),
            mock.patch.object(tc, "_replace_issues"),
        ):
            ingested = tc.process_and_ingest_telegram_post(
                fake_conn,
                self._post(),
                source_name="اليوم السابع (تليجرام)",
                use_llm_analysis=False,
            )

        self.assertTrue(ingested)
        upsert_doc.assert_called_once()
        self.assertEqual(upsert_doc.call_args.kwargs["source_type"], "telegram")
        upsert_article.assert_called_once()
        self.assertEqual(upsert_article.call_args.kwargs["source_document_id"], 501)
        fake_conn.commit.assert_called_once()

    def test_skips_already_ingested_post(self):
        fake_cursor = mock.MagicMock()
        fake_cursor.fetchone.return_value = (123,)
        fake_conn = mock.MagicMock()
        fake_conn.cursor.return_value.__enter__.return_value = fake_cursor

        with mock.patch.object(tc, "_upsert_article") as upsert_article:
            ingested = tc.process_and_ingest_telegram_post(fake_conn, self._post(), source_name="x")

        self.assertFalse(ingested)
        upsert_article.assert_not_called()
        fake_conn.commit.assert_not_called()

    def test_fallback_category_and_governorate_detection(self):
        gov, category, tone, summary = tc._fallback_fields(
            "افتتاح مشروع جديد في القاهرة بحضور المحافظ"
        )
        self.assertEqual(gov, "القاهرة")
        self.assertTrue(category)
        self.assertEqual(tone, "إيجابي")
        self.assertTrue(summary)


class TelegramContractTests(unittest.TestCase):
    def test_source_type_enum_includes_telegram(self):
        self.assertEqual(SourceType.TELEGRAM.value, "telegram")

    def test_migration_relaxes_both_checks_and_views(self):
        sql = (PROJECT_ROOT / "sql" / "migrations" / "011_telegram_sources.sql").read_text(
            encoding="utf-8"
        )
        self.assertIn("content_sources_source_type_check", sql)
        self.assertIn("source_documents_source_type_check", sql)
        self.assertIn("'telegram'", sql)
        self.assertIn("eligible_gold_articles", sql)
        self.assertIn("eligible_rag_articles", sql)
        self.assertIn("schema_migrations", sql)
        self.assertIn("011_telegram_sources", sql)

    def test_telegram_documents_are_public_text(self):
        document = SourceDocument(
            source_type=SourceType.TELEGRAM,
            source_id="https://t.me/youm7official/1001",
            original_url="https://t.me/youm7official/1001",
            title="عاجل: ارتفاع أسعار الذهب في مصر اليوم",
            source_name="اليوم السابع (تليجرام)",
        )
        text = DocumentText(
            kind="article_text",
            provenance=TextProvenance.PUBLISHER_ARTICLE,
            text="عاجل: ارتفاع أسعار الذهب في مصر اليوم",
        )

        self.assertTrue(
            text.is_usable_for(document, PermissionOperation.RETRIEVE, None)
        )
        legacy = to_legacy_article_input(document, text)
        self.assertEqual(legacy["source_type"], "telegram")

    def test_newspaper_family_includes_telegram_retrieval(self):
        from src.rag_engine import _expand_source_types_for_public_text

        self.assertEqual(
            set(_expand_source_types_for_public_text(("newspaper",)) or ()),
            {"newspaper", "telegram"},
        )
        self.assertEqual(
            set(_expand_source_types_for_public_text(("youtube",)) or ()),
            {"youtube"},
        )
        self.assertIsNone(_expand_source_types_for_public_text(None))

    def test_api_exposes_telegram_endpoints(self):
        from api.app import app

        paths = {route.path for route in app.routes}
        self.assertIn("/api/telegram", paths)
        self.assertIn("/api/telegram/sources", paths)
        self.assertIn("/api/admin/ingest-telegram", paths)
        self.assertIn("/api/personalized-feed", paths)
        self.assertIn("/api/events/{event_id}", paths)


if __name__ == "__main__":
    unittest.main()
