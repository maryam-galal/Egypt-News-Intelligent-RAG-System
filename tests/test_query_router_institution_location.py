"""Routing regressions for institution addresses versus governorate filters."""
import unittest

from src.llm_analyzer import _normalize_arabic_for_match
from src.query_router import route_query_fast_path
from src.rag_engine import _detect_category_from_text


class InstitutionLocationRoutingTests(unittest.TestCase):
    def test_embassy_address_does_not_become_cairo_governorate(self):
        routed = route_query_fast_path(
            "ما موقف سفارة فلسطين بالقاهرة من وقف إطلاق النار في غزة؟"
        )
        self.assertIsNotNone(routed)
        self.assertEqual(routed.intent, "news_search")
        self.assertIsNone(routed.governorate)
        self.assertIsNone(routed.city)

    def test_genuine_cairo_news_keeps_governorate_filter(self):
        routed = route_query_fast_path("أخبار القاهرة اليوم")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.intent, "news_search")
        self.assertEqual(routed.governorate, "القاهرة")

    def test_cairo_governorate_phrase_keeps_filter(self):
        routed = route_query_fast_path("ما آخر أخبار محافظة القاهرة؟")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.governorate, "القاهرة")


class CategoryDetectionTests(unittest.TestCase):
    def test_sanitation_is_not_the_health_category(self):
        question = (
            "ما آخر المستجدات المتعلقة بـالصرف الصحي في الإسكندرية "
            "خلال آخر يومين؟"
        )
        self.assertEqual(
            _detect_category_from_text(_normalize_arabic_for_match(question)),
            "مجتمع",
        )

    def test_health_still_detects_health(self):
        self.assertEqual(
            _detect_category_from_text(_normalize_arabic_for_match("أخبار الصحة في القاهرة")),
            "صحة",
        )


if __name__ == "__main__":
    unittest.main()
