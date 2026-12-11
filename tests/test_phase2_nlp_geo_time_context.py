"""Offline unit tests for Phase 2: QWERTY->Arabic, lexicons, geo/institution/country disambiguation, dates & follow-ups."""
from __future__ import annotations

import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from src.arabic_query import (
    detect_and_convert_english_keyboard_arabic,
    is_latest_news_request,
    meaningful_query_tokens,
    normalize_query_text,
    understand_query,
)
from src.date_window import DateWindowError, parse_date_window
from src.location_reference import institutional_governorates, is_institutional_place_mention
from src.query_router import (
    is_conversational_followup,
    resolve_conversational_followup,
    route_query_fast_path,
)
from src.rag_engine import (
    _detect_all_governorates_from_text,
    _detect_category_from_text,
    _extract_requested_item_count,
    _extract_target_date_from_question,
    _is_count_or_stats_question,
    classify_user_intent,
)

CAIRO = ZoneInfo("Africa/Cairo")
NOW = datetime(2026, 12, 8, 12, 0, tzinfo=CAIRO)


class QwertyAndLexiconTests(unittest.TestCase):
    def test_qwerty_english_keyboard_arabic_is_converted(self):
        # "اخبار مصر" -> "hofhv lwv", "القاهرة" -> "hgrhivm", "ايه الاخبار" -> "hdi hghofhv"
        self.assertIn("اخبار", normalize_query_text("hofhv lwv"))
        self.assertIn("مصر", normalize_query_text("hofhv lwv"))
        self.assertIn("القاهره", normalize_query_text("hgrhivm"))
        self.assertTrue(is_latest_news_request("hdi hghofhv"))
        self.assertEqual(classify_user_intent("hdi hghofhv"), "latest_news")

    def test_genuine_english_and_codes_are_not_corrupted(self):
        self.assertEqual(detect_and_convert_english_keyboard_arabic("latest news in Egypt"), "latest news in Egypt")
        self.assertEqual(detect_and_convert_english_keyboard_arabic("IMF"), "IMF")
        self.assertEqual(detect_and_convert_english_keyboard_arabic("7lCnSmQBrD4"), "7lCnSmQBrD4")

    def test_elongated_arabic_is_collapsed(self):
        self.assertEqual(normalize_query_text("اخبااااار مصصر"), "اخبار مصصر")
        self.assertEqual(normalize_query_text("القاااااهرة"), "القاهره")

    def test_repeated_arabic_letters_and_punctuation_normalize_for_retrieval(self):
        malformed = "اااااسعااااار الدددددهب النهارررررردة بكااااام؟؟؟"
        self.assertEqual(
            normalize_query_text(malformed),
            normalize_query_text("أسعار الذهب النهارده بكام؟"),
        )
        self.assertEqual(
            normalize_query_text("اخبااااار النهارده بكام???"),
            normalize_query_text("أخبار النهارده بكام"),
        )
        self.assertEqual(
            normalize_query_text("BBC الذهب 24K"),
            normalize_query_text("BBC الذهب 24K"),
        )
        city_name = normalize_query_text("مدينة الدهب")
        self.assertIn("الدهب", city_name)
        self.assertNotIn("الذهب", city_name)

    def test_al_prefixed_lexicons_and_polite_fillers_work_for_latest_news(self):
        for q in (
            "أخبار النهارده",
            "ماذا يحدث الآن؟",
            "من فضلك آخر الأخبار",
            "لو سمحت أهم الأخبار المحلية",
            "أخبار مصر اليوم",
        ):
            self.assertTrue(is_latest_news_request(q), msg=f"Expected latest_news for {q}")
            self.assertEqual(meaningful_query_tokens(q), [], msg=f"Unexpected stray tokens for {q}")


class GeoInstitutionAndCityDisambiguationTests(unittest.TestCase):
    def test_ambiguous_city_names_do_not_hijack_non_city_questions(self):
        self.assertEqual(_detect_all_governorates_from_text("اتفاق باريس للمناخ"), [])
        self.assertEqual(_detect_all_governorates_from_text("سعر دهب عيار 21 اليوم"), [])
        self.assertEqual(_detect_all_governorates_from_text("حرب اكتوبر المجيدة"), [])
        self.assertEqual(_detect_all_governorates_from_text("اسر الشهداء في غزة"), [])
        self.assertEqual(_detect_all_governorates_from_text("نتائج الصف الاول الثانوي"), [])
        self.assertEqual(_detect_all_governorates_from_text("اتفاق الوقف الفوري لاطلاق النار"), [])
        self.assertEqual(_detect_all_governorates_from_text("قصف رفح في قطاع غزة"), [])
        # Genuine city mentions still resolve
        self.assertEqual(_detect_all_governorates_from_text("اخبار مدينة 6 اكتوبر بالجيزة"), ["الجيزة"])
        self.assertEqual(_detect_all_governorates_from_text("السياحة في مدينة دهب بجنوب سيناء"), ["جنوب سيناء"])

    def test_genitive_institutions_and_cities_are_suppressed(self):
        self.assertIn("القاهرة", institutional_governorates("جامعة القاهرة تعلن جدول الامتحانات"))
        self.assertIn("القاهرة", institutional_governorates("مطار القاهرة يستقبل وفدا دوليا"))
        self.assertIn("الإسكندرية", institutional_governorates("ميناء الاسكندرية يستقبل سفينة شحن"))
        self.assertIn("القاهرة", institutional_governorates("ما تفاصيل بيان سفارة فلسطين بالقاهرة"))
        self.assertTrue(is_institutional_place_mention("جامعة طنطا تعلن نتيجة الامتحانات", "طنطا"))
        # Genuine local news still keeps Cairo
        self.assertNotIn("القاهرة", institutional_governorates("حريق كبير في القاهرة اليوم"))


class UnifiedDatesAndIntentPrecisionTests(unittest.TestCase):
    def test_newspaper_names_with_today_do_not_trigger_last_24h(self):
        self.assertEqual(parse_date_window("اخبار اليوم السابع عن الاقتصاد", now=NOW).preset, "all")
        self.assertEqual(parse_date_window("ماذا نشر المصري اليوم عن القمح؟", now=NOW).preset, "all")
        self.assertIsNone(_extract_target_date_from_question("اخبار اليوم السابع عن الاقتصاد"))

    def test_upcoming_event_date_and_tomorrow_do_not_crash_or_query_future_publication(self):
        win = parse_date_window("موعد مباراة الاهلي يوم 25 ديسمبر", now=NOW)
        self.assertEqual(win.preset, "all")
        self.assertIsNone(_extract_target_date_from_question("طقس بكره في القاهرة"))
        self.assertIsNone(_extract_target_date_from_question("مواعيد مباريات غدا"))
        # Explicit future date_to in UI picker STILL raises DateWindowError (HTTP 422)
        with self.assertRaises(DateWindowError):
            parse_date_window("أخبار مصر", date_from="2026-12-20", date_to="2026-12-25", now=NOW)

    def test_colloquial_dates_supported_in_date_window(self):
        self.assertEqual(parse_date_window("أخبار إمبارح", now=NOW).preset, "yesterday")
        self.assertEqual(parse_date_window("أخبار النهارده", now=NOW).preset, "last_24h")
        self.assertEqual(parse_date_window("أخبار آخر 5 أيام", now=NOW).preset, "custom")

    def test_intent_precision_fixes(self):
        # Greeting prefix + real question is NOT chitchat
        self.assertEqual(classify_user_intent("السلام عليكم، ما هي آخر أخبار سعر الدولار اليوم؟"), "news_query")
        routed = route_query_fast_path("السلام عليكم، ما هي آخر أخبار سعر الدولار اليوم؟")
        self.assertIsNotNone(routed)
        self.assertNotEqual(routed.intent, "chitchat")
        # Egypt administrative capital / building code NOT out_of_domain
        self.assertEqual(classify_user_intent("ما أخبار العاصمة الإدارية الجديدة؟"), "news_query")
        self.assertEqual(classify_user_intent("تفاصيل كود البناء الموحد"), "news_query")
        # Factual count questions NOT hijacked by count_stats
        self.assertFalse(_is_count_or_stats_question("ما عدد ضحايا الحادث في الوراق؟"))
        self.assertFalse(_is_count_or_stats_question("ما اجمالي استثمارات قناة السويس؟"))
        self.assertTrue(_is_count_or_stats_question("كم عدد اخبار الرياضة اليوم؟"))
        # Hotels not mapped to art; dates not overriding top_k
        self.assertNotEqual(_detect_category_from_text("اشغال الفنادق في الغردقة"), "فن")
        self.assertEqual(_extract_requested_item_count("حرب 6 اكتوبر", default_k=5), 5)
        self.assertEqual(_extract_requested_item_count("اهم 3 اخبار اليوم", default_k=5), 3)


class ConversationalFollowupIsolationTests(unittest.TestCase):
    def test_explicit_name_correction_preserves_new_title_and_entity(self):
        history = [
            {"role": "user", "content": "من هو حسام حسن؟"},
            {"role": "assistant", "content": "أحتاج إلى دليل يحدد الشخص المقصود."},
        ]
        correction = "أقصد كابتن هيام حسن"
        self.assertTrue(is_conversational_followup(correction, history))
        resolved, used = resolve_conversational_followup(correction, history)
        self.assertTrue(used)
        self.assertIn("كابتن", resolved)
        self.assertIn("هيام حسن", resolved)
        self.assertNotIn("حسام حسن", resolved)

    def test_followup_replaces_governorate_or_date_without_carrying_stale_constraints(self):
        history = [
            {"role": "user", "content": "أخبار الأمطار في الإسكندرية اليوم"},
            {"role": "assistant", "content": "شهدت الإسكندرية أمطارًا غزيرة اليوم."},
        ]
        self.assertTrue(is_conversational_followup("والجيزة؟", history))
        resolved, used = resolve_conversational_followup("والجيزة؟", history)
        self.assertTrue(used)
        self.assertIn("الجيزة", resolved)
        self.assertNotIn("الإسكندرية", resolved)

        resolved_date, used_date = resolve_conversational_followup("وإمبارح؟", history)
        self.assertTrue(used_date)
        self.assertIn("إمبارح", resolved_date)
        self.assertNotIn("اليوم", resolved_date)

    def test_pronominal_followup_anchors_to_prior_topic(self):
        history = [
            {"role": "user", "content": "ما تفاصيل حريق الوراق؟"},
            {"role": "assistant", "content": "اندلع حريق في الوراق..."},
        ]
        resolved, used = resolve_conversational_followup("وما أسباب ذلك؟", history)
        self.assertTrue(used)
        self.assertIn("حريق الوراق", resolved)

    def test_unrelated_new_question_is_completely_isolated(self):
        history = [
            {"role": "user", "content": "ما تفاصيل حريق الوراق في الجيزة؟"},
            {"role": "assistant", "content": "اندلع حريق في الوراق..."},
        ]
        self.assertFalse(is_conversational_followup("سعر الذهب اليوم في مصر", history))
        resolved, used = resolve_conversational_followup("سعر الذهب اليوم في مصر", history)
        self.assertFalse(used)
        self.assertEqual(resolved, "سعر الذهب اليوم في مصر")


if __name__ == "__main__":
    unittest.main()
