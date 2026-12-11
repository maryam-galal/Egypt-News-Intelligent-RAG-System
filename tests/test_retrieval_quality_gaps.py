"""Focused deterministic regressions for retrieval and evidence-quality gaps."""
import unittest
from datetime import date, datetime

from src.rag_engine import (
    _build_gold_price_answer,
    _build_bare_person_scope_answer,
    _build_nickname_nationality_caveat,
    _diversify_candidates,
    _gold_price_mentions,
    _gold_result_evidence_assessment,
    _item_matches_domain,
    _item_matches_sports_biography,
    _youtube_personal_context_for_bare_identity,
)
from src.rag_evidence_assessment import (
    _fuel_price_supported,
    _weather_forecast_date_matches,
    assess_evidence,
)


class RetrievalQualityGapTests(unittest.TestCase):
    TODAY = date(2026, 12, 10)

    def test_wider_window_can_keep_multiple_identity_sources_without_quotas(self):
        rows = [
            {"title": f"Distinct report {n}", "summary_generated": f"Unique evidence phrase {n} about a public person", "source_name": f"Outlet {n}", "score": 10 - n}
            for n in range(14)
        ]
        self.assertEqual(len(_diversify_candidates(rows, top_k=14, broad_query=True)), 14)

    def test_syndicated_copy_with_changed_title_is_suppressed(self):
        shared = "The committee announced the detailed plan after reviewing regional hospital vaccination data and public health measures today"
        rows = [
            {"title": "Committee announces public health plan", "summary_generated": shared, "source_name": "Outlet A", "score": 9},
            {"title": "New measures announced for hospitals", "summary_generated": shared, "source_name": "Outlet B", "score": 8},
            {"title": "Separate local clinic opens", "summary_generated": "A different local clinic opened after a separate funding decision", "source_name": "Outlet C", "score": 7},
        ]
        selected = _diversify_candidates(rows, top_k=3, broad_query=True)
        self.assertEqual([row["source_name"] for row in selected], ["Outlet A", "Outlet C"])

    def test_reposts_of_same_local_event_are_not_counted_as_independent(self):
        rows = [
            {
                "title": "قافلة طبية تنجح في الكشف الطبي وصرف العلاج بالمجان ل 631 مواطنا بقرية خزام في قنا",
                "summary_generated": "قافلة خزام الطبية بمحافظة قنا قدمت الكشف والعلاج بالمجان إلى 631 مواطنا.",
                "source_name": "Outlet A", "published_at": "2026-12-06", "score": 9,
            },
            {
                "title": "الكشف والعلاج مجانا.. قافلة طبية تخدم 631 مواطنا في قرية خزام بقنا",
                "summary_generated": "قافلة خزام الطبية بمحافظة قنا قدمت الكشف والعلاج بالمجان إلى 631 مواطنا.",
                "source_name": "Outlet B", "published_at": "2026-12-06", "score": 8,
            },
            {
                "title": "مستشفى ساقلتة ينقذ فتاة بعد تناول أقراص دواء",
                "summary_generated": "فرق مستشفى ساقلتة في سوهاج أنقذت فتاة بعد تناول جرعة دواء.",
                "source_name": "Outlet C", "published_at": "2026-12-06", "score": 7,
            },
        ]
        selected = _diversify_candidates(rows, top_k=3, broad_query=True)
        self.assertEqual([row["source_name"] for row in selected], ["Outlet A", "Outlet C"])

    def test_canadian_domestic_health_story_is_not_egyptian_health_news(self):
        item = {
            "source_type": "newspaper",
            "title": "تحور فيروس كورونا الجديد اكتشف في Canada",
            "summary_generated": "رصدت السلطات الصحية التحور داخل المدن الكندية.",
            "chunks": ["أعلنت السلطات الصحية في كندا اكتشاف تحور جديد لفيروس كورونا."],
        }
        self.assertFalse(_item_matches_domain(item, "health"))

    def test_foreign_health_story_with_explicit_egyptian_impact_is_kept(self):
        item = {
            "source_type": "newspaper",
            "title": "تحور فيروس كورونا الجديد في Canada وتأثيره على مصر",
            "summary_generated": "تتابع وزارة الصحة المصرية أثر التحور على المسافرين القادمين إلى مصر. Egyptian authorities monitor the impact in Egypt.",
            "chunks": ["تتابع وزارة الصحة المصرية أثر التحور على المسافرين القادمين إلى مصر. Egyptian authorities monitor the impact in Egypt."],
        }
        self.assertTrue(_item_matches_domain(item, "health"))

    def test_global_health_study_without_egyptian_event_link_is_excluded(self):
        item = {
            "source_type": "newspaper",
            "title": "دراسة عالمية عن مخاطر الحليب الخام على الصحة",
            "summary_generated": "حللت الدراسة بيانات من عدة دول حول مخاطر العدوى.",
            "chunks": ["حللت الدراسة بيانات دولية عن العدوى."],
        }
        self.assertFalse(_item_matches_domain(item, "health"))

    def test_nickname_does_not_become_verified_nationality(self):
        item = {
            "source_type": "newspaper",
            "title": "بعد نجاحها في الثانوية.. سوزي الأردنية تعلن خطبتها قريبا",
            "summary_generated": "أعلنت سوزي نجاحها في الثانوية العامة ومجموعها 205 درجات.",
            "chunks": ["أعلنت سوزي نجاحها في الثانوية العامة ومجموعها 205 درجات."],
            "source_name": "أخبار اليوم",
            "published_at": "2026-12-10T14:18:00+02:00",
        }
        result = _build_nickname_nationality_caveat("من هي سوزي الأردنية؟", [item], 5)
        self.assertIsNotNone(result)
        self.assertTrue(result["identity_nickname_caveat"])
        self.assertIn("لا يثبت صراحةً الجنسية أو الأصل", result["answer"])

    def test_bare_person_question_is_qualified_and_asks_for_disambiguation(self):
        item = {
            "source_type": "newspaper", "article_id": 9,
            "title": "حسام حسن ومعتمد جمال خارج المنافسة على جائزة أفضل مدرب في إفريقيا",
            "summary_generated": "حسام حسن مدرب منتخب مصر ومعتمد جمال مدرب الزمالك خارج سباق الجائزة.",
            "chunks": ["حسام حسن مدرب منتخب مصر خارج سباق جائزة أفضل مدرب."],
            "source_name": "القاهرة 24", "category": "رياضة", "governorate": None,
            "canonical_url": "https://example.test/story", "published_at": "2026-11-25",
        }
        result = _build_bare_person_scope_answer("من هو حسام حسن؟", [item], 5)
        self.assertIsNotNone(result)
        self.assertTrue(result["ambiguous_person_name"])
        self.assertIn("قد يشير الاسم إلى أكثر من شخص", result["answer"])
        self.assertIn("إذا كنت تقصد شخصًا آخر", result["answer"])

    def test_explicit_body_nationality_evidence_is_not_downgraded_to_nickname(self):
        item = {
            "source_type": "newspaper",
            "title": "سوزي الأردنية في خبر جديد",
            "chunks": ["قالت التحقيقات إنها تحمل الجنسية الأردنية."],
        }
        self.assertIsNone(_build_nickname_nationality_caveat("من هي سوزي الأردنية؟", [item], 5))

    def test_personal_divorce_video_does_not_answer_sports_biography(self):
        item = {
            "source_type": "youtube",
            "title": "قصة طلاق مدرب منتخب مصر حسام حسن",
            "chunks": ["حسام حسن مدرب منتخب مصر وتدور الحلقة حول خلافاته الزوجية."],
        }
        self.assertFalse(_item_matches_sports_biography(
            "أقصد كابتن حسام حسن لاعب ومدرب منتخب مصر", item
        ))

    def test_divorce_video_cannot_identify_person_from_an_incidental_name(self):
        item = {
            "source_type": "youtube",
            "title": "محامي يكشف تفاصيل قضية طلاق مرتبطة باسم حسام حسن",
            "chunks": ["حسام حسن هو المحامي في القضية، وذكر اسمه أثناء حديثه عن الطلاق."],
            "published_at": "2026-12-03",
        }
        assessment = assess_evidence("من هو حسام حسن؟", [item])
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.reason, "off_topic_personal_transcript")
        self.assertTrue(_youtube_personal_context_for_bare_identity(
            "من هو حسام حسن؟", item
        ))

    def test_video_title_does_not_veto_a_direct_sports_identity_story(self):
        item = {
            "source_type": "youtube",
            "title": "حسام حسن يتحدث عن المنتخب والتدريب",
            "chunks": ["حسام حسن مدرب منتخب مصر."],
        }
        self.assertFalse(_youtube_personal_context_for_bare_identity("من هو حسام حسن؟", item))

    def test_direct_sports_biography_evidence_is_retained(self):
        item = {
            "source_type": "newspaper",
            "title": "حسام حسن.. لاعب ومدرب منتخب مصر",
            "summary_generated": "حسام حسن لاعب دولي سابق ومدرب منتخب مصر.",
            "chunks": ["حسام حسن لاعب دولي سابق وتولى تدريب منتخب مصر."],
        }
        self.assertTrue(_item_matches_sports_biography(
            "أقصد كابتن حسام حسن لاعب ومدرب منتخب مصر", item
        ))
        assessment = assess_evidence("حسام حسن مدرب منتخب مصر", [item])
        self.assertTrue(assessment.sufficient, assessment.reason)

    def test_gold_extractor_ignores_conditional_forecast_prices(self):
        transcript = (
            "لو الحرب رجعت ممكن يحصل انخفاض كبير. وجرام الذهب عيار 21 ينزل لسعر "
            "ال 5,200 جنيه او 5,300 جنيه. ولكن لن يصل جرام الذهب عيار 21 لسعر ال 5,000 جنيه. "
            "ومن دلوقتي عيار 21 سيتخطى حاجز ال 6500 جنيه وممكن يوصل لسعر ال 7000 جنيه. "
            "سعر جرام الذهب عيار 21 لو معاك هتبيعه ب 5950 جنيه. "
            "سعر جرام الذهب عيار 24 لو معاك هتبيع ب 6800 جنيه. "
            "سعر جرام الذهب عيار 18 لو معاك هتبيع ب 5098 جنيه."
        )
        values = {int(mention["value"]) for mention in _gold_price_mentions(transcript)}
        for forecast in (5000, 5200, 5300, 6500, 7000):
            self.assertNotIn(forecast, values)
        self.assertTrue({5950, 6800, 5098}.issubset(values))

    def test_gold_answer_uses_actual_sale_price_not_forecast_and_quotes_it(self):
        item = {
            "source_type": "youtube",
            "title": "أسعار الذهب اليوم في مصر عيار 21 الجمعة 2026/12/11",
            "published_at": "2026-12-10T18:49:00+02:00",
            "_timed_chunks": [
                ("وجرام الذهب عيار 21 ينزل لسعر ال 5,200 جنيه او 5,300 جنيه.", 1000, 6000),
                ("سعر جرام الذهب عيار 24 لو معاك هتبيع ب 6800", 7000, 9000),
                ("سعر جرام الذهب عيار 18 لو معاك هتبيع ب 5098", 10000, 12000),
                ("بالنسبه لجرام الذهب عيار 21 لو", 13000, 14000),
                ("معاك هتبيعه ب 5950", 14000, 16000),
            ],
        }
        result = _build_gold_price_answer(
            [item], now=datetime(2026, 12, 11, 10)
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["gold_price"]["carat_prices"][21], 5950)
        self.assertNotIn("5,300", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        quote = result["sources"][0]["supporting_quote"]
        self.assertIn("5950", quote)
        self.assertIn("عيار 21", quote)

    def test_gold_result_evidence_assessment_reflects_gold_contract(self):
        class _InsufficientAssessment:
            def as_dict(self):
                return {
                    "sufficient": False,
                    "reason": "insufficient_subject_coverage",
                    "confidence": 0.5,
                    "matched_terms": [],
                    "entity_terms": [],
                    "claim_terms": [],
                    "subject_terms": [],
                    "relation_terms": [],
                    "markers": [],
                    "usable_items": 0,
                }

        gold_result = {
            "answer": "آخر تحديث موثق لأسعار الذهب بتاريخ 11 ديسمبر 2026: عيار 21 نحو 5,950 جنيهًا للجرام. [1]",
            "sources": [
                {"source_type": "youtube"},
                {"source_type": "newspaper"},
            ],
        }
        result = _gold_result_evidence_assessment(gold_result, _InsufficientAssessment())
        self.assertTrue(result["sufficient"])
        self.assertEqual(result["reason"], "gold_price_contract")
        self.assertEqual(result["usable_items"], 2)
        # The generic batch assessment must not be reported as the response's
        # evidence assessment for a gold-contract answer.
        self.assertNotEqual(result["reason"], "insufficient_subject_coverage")

    def test_future_date_in_gold_video_title_invalidates_undated_today_claim(self):
        result = _build_gold_price_answer(
            [{
                "source_type": "youtube",
                "title": "أسعار الذهب اليوم عيار 21 2026/12/11 في مصر",
                "published_at": "2026-12-10T18:49:00+02:00",
                "_timed_chunks": [
                    ("أسعار الذهب اليوم عيار 21 بسعر 5300 جنيه للجرام", 1000, 6000),
                ],
            }],
            now=datetime(2026, 12, 10, 20),
        )
        self.assertIsNotNone(result)
        self.assertIsNone(result["gold_price"]["latest_date"])
        self.assertEqual(result["sources"], [])

    def test_nationwide_weather_bulletin_without_literal_egypt_word_is_accepted(self):
        item = {
            "source_type": "newspaper",
            "title": "شبورة وأمطار خفيفة.. تفاصيل حالة الطقس اليوم الجمعة ودرجات الحرارة المتوقعة",
            "summary_generated": (
                "أعلنت الهيئة العامة للأرصاد الجوية عن حالة الطقس المتوقعة اليوم الجمعة، "
                "حيث يسود طقس معتدل إلى مائل للبرودة نهارًا، مع فرص أمطار خفيفة "
                "على السواحل الشمالية وشمال الوجه البحري."
            ),
            "chunks": [
                "توقع وجود شبورة مائية كثيفة في الساعات الأولى من الصباح على القاهرة والمحافظات."
            ],
            "published_at": "2026-12-11T07:30:00+02:00",
        }
        assessment = assess_evidence(
            "ما توقعات الطقس في مصر اليوم؟",
            [item],
            now=datetime(2026, 12, 11, 10),
        )
        self.assertTrue(assessment.sufficient, assessment.reason)
        self.assertEqual(assessment.reason, "sufficient")

    def test_weather_accepts_previous_evening_forecast_for_today(self):
        item = {"published_at": "2026-12-09T20:00:00+02:00"}
        self.assertTrue(_weather_forecast_date_matches(item, "توقعات الطقس الخميس", today=self.TODAY))

    def test_weather_rejects_last_weeks_same_weekday(self):
        item = {"published_at": "2026-12-02T20:00:00+02:00"}
        self.assertFalse(_weather_forecast_date_matches(item, "توقعات الطقس الخميس", today=self.TODAY))

    def test_weather_accepts_same_day_bulletin_naming_today(self):
        item = {"published_at": "2026-12-10T09:00:00+02:00"}
        self.assertTrue(_weather_forecast_date_matches(item, "توقعات الطقس الخميس", today=self.TODAY))

    def test_current_fuel_price_requires_actual_pump_price(self):
        good = {
            "published_at": "2026-12-10T09:00:00+02:00",
            "title": "أسعار البنزين والسولار",
        }
        weak = "تدرس الحكومة تكلفة دعم الوقود وأثر أسعار النفط العالمية على الموازنة"
        strong = "السعر الحالي: بنزين 95 بسعر 17.00 جنيه للتر والسولار 15.50 جنيه للتر"
        self.assertFalse(_fuel_price_supported(good, weak, today=self.TODAY))
        self.assertTrue(_fuel_price_supported(
            good, strong, today=self.TODAY,
            question_norm="ما أسعار البنزين والسولار حاليا",
        ))

    def test_current_fuel_price_requires_both_requested_fuel_types(self):
        item = {"published_at": "2026-12-10T09:00:00+02:00"}
        only_gasoline = "السعر الحالي: بنزين 95 بسعر 17.00 جنيه للتر"
        self.assertFalse(_fuel_price_supported(
            item, only_gasoline, today=self.TODAY,
            question_norm="أسعار البنزين والسولار حاليا",
        ))

    def test_old_pump_price_is_not_current_evidence(self):
        item = {"published_at": "2026-12-01T09:00:00+02:00"}
        text = "السعر الحالي بنزين 95 بسعر 17.00 جنيه للتر والسولار 15.50 جنيه للتر"
        self.assertFalse(_fuel_price_supported(
            item, text, today=self.TODAY,
            question_norm="أسعار البنزين والسولار حاليا",
        ))

    def test_current_fuel_question_rejects_subsidy_article(self):
        item = {
            "source_type": "newspaper",
            "title": "دعم الوقود يضغط على الموازنة",
            "summary_generated": "تبحث الحكومة تكلفة دعم الوقود وأسعار النفط العالمية.",
            "chunks": ["تبحث الحكومة تكلفة دعم الوقود وأسعار النفط العالمية."],
            "published_at": "2026-12-10T09:00:00+02:00",
        }
        assessment = assess_evidence(
            "ما أسعار البنزين والسولار في مصر حاليا؟", [item],
            now=datetime(2026, 12, 10, 12),
        )
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.reason, "insufficient_fuel_price_evidence")

    def test_current_fuel_question_accepts_complete_fresh_pump_evidence(self):
        item = {
            "source_type": "newspaper",
            "title": "أسعار البنزين والسولار الحالية في مصر",
            "summary_generated": "السعر الحالي لبنزين 95 هو 17.00 جنيه للتر والسولار 15.50 جنيه للتر.",
            "chunks": ["في مصر السعر الحالي لبنزين 95 هو 17.00 جنيه للتر والسولار 15.50 جنيه للتر."],
            "published_at": "2026-12-10T09:00:00+02:00",
        }
        assessment = assess_evidence(
            "ما أسعار البنزين والسولار في مصر حاليا؟", [item],
            now=datetime(2026, 12, 10, 12),
        )
        self.assertTrue(assessment.sufficient, assessment.reason)


if __name__ == "__main__":
    unittest.main()
