"""Unit tests for retrieval-first evidence assessment and location handling."""
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from src.llm_analyzer import _normalize_arabic_for_match
from src.location_reference import (
    institutional_governorates,
    strip_institutional_governorates,
)
from src.rag_evidence_assessment import (
    assess_evidence,
    extract_question_terms,
    marker_matches_text,
)

EMBASSY_QUESTION = "ما موقف سفارة فلسطين بالقاهرة من وقف إطلاق النار في غزة؟"

FACTORY_FIRE = {
    "title": "حريق ضخم في مصنع بمنطقة القاهرة",
    "summary_generated": "اندلع حريق كبير في مصنع، ولم ترد تفاصيل عن وقف إطلاق النار.",
    "chunks": ["نشب حريق كبير في مصنع بالقاهرة وتمت السيطرة عليه."],
}

EMBASSY_TRANSCRIPT = {
    "title": "القائم بأعمال سفارة فلسطين بالقاهرة لإكسترا نيوز",
    "summary_generated": "",
    "chunks": [
        "قال القائم بأعمال سفارة فلسطين بالقاهرة إنه لا يوجد وقف حقيقي "
        "لإطلاق النار في قطاع غزة.",
    ],
}


CAUSE_RAIN_QUESTION = "ما الذي حدث في الإسكندرية بسبب الأمطار الغزيرة؟"

CAUSE_RAIN_TRANSCRIPT = {
    "source_type": "youtube",
    "title": "تحذير عاجل من الأرصاد بسبب حالة الطقس",
    "summary_generated": "",
    "chunks": [
        "[0 ms] اهلا بكم مشاهدينا في نشره اخباريه جديده من صدي البلد نبداها معكم "
        "بحاله الطقس اليوم الثلاثاء. حيث كشفت هيئه الارصاد الجويه عن استمرار فرص "
        "سقوط الامطار الغزيره علي منطقه الاسكندريه مع تكاثر السحب الرعضيه الممطره. "
        "تشير اخر صور الاقمار الصناعيه لوجود سحب رعضيه ممطره قباله سواحل شمال الدلتا. "
        "وحذرت هيئه الارصاد الجويه من تاثيرات الظواهر الجويه المتوقعه وناشدت المواطنين "
        "بمحافظه الاسكندريه باتخاذ الاجراءات اللازمه."
    ],
}


class InstitutionalLocationTests(unittest.TestCase):
    def test_embassy_address_is_not_a_governorate_filter(self):
        normalized = _normalize_arabic_for_match(EMBASSY_QUESTION)
        self.assertEqual(institutional_governorates(normalized), {"القاهرة"})
        self.assertEqual(
            strip_institutional_governorates(normalized, ["القاهرة"]),
            [],
        )

    def test_genuine_cairo_news_filter_is_preserved(self):
        normalized = _normalize_arabic_for_match("أخبار القاهرة اليوم")
        self.assertEqual(institutional_governorates(normalized), set())
        self.assertEqual(
            strip_institutional_governorates(normalized, ["القاهرة"]),
            ["القاهرة"],
        )

    def test_mixed_institutional_and_topic_mention_keeps_filter(self):
        normalized = _normalize_arabic_for_match(
            "سفارة فلسطين بالقاهرة وأخبار القاهرة"
        )
        self.assertEqual(institutional_governorates(normalized), set())

    def test_institution_with_news_topic_keeps_governorate_filter(self):
        normalized = _normalize_arabic_for_match(
            "وزارة الصحة تتابع أخبار القاهرة"
        )
        self.assertEqual(institutional_governorates(normalized), set())
        self.assertEqual(
            strip_institutional_governorates(normalized, ["القاهرة"]),
            ["القاهرة"],
        )

    def test_incident_at_a_company_is_not_an_institutional_address(self):
        normalized = _normalize_arabic_for_match("حريق في شركة بالقاهرة")
        self.assertEqual(institutional_governorates(normalized), set())


class EvidenceAssessmentTests(unittest.TestCase):
    def test_question_terms_preserve_entities_and_claims(self):
        terms = extract_question_terms(EMBASSY_QUESTION)
        self.assertIn("سفاره", terms.entity_terms)
        self.assertIn("فلسطين", terms.entity_terms)
        self.assertIn("غزه", terms.entity_terms)
        self.assertIn("وقف", terms.claim_terms)
        self.assertIn("اطلاق", terms.claim_terms)
        self.assertIn("نار", terms.claim_terms)

    def test_temporal_words_are_not_subjects(self):
        terms = extract_question_terms(
            "ما آخر المستجدات المتعلقة بـالصرف الصحي في الإسكندرية "
            "خلال خلال آخر يومين؟"
        )
        self.assertNotIn("يومين", terms.entity_terms)
        self.assertIn("صرف", terms.entity_terms)
        self.assertIn("اسكندريه", terms.entity_terms)

    def test_competition_stage_after_fi_is_not_a_location(self):
        terms = extract_question_terms(
            "ما نتيجة مباراة المغرب والنيجر في تصفيات كأس أمم أفريقيا 2027؟"
        )
        self.assertEqual(terms.location_terms, ())
        self.assertIn("مغرب", terms.entity_terms)
        self.assertIn("نيجر", terms.entity_terms)
        self.assertIn("نتيجه", terms.claim_terms)
        self.assertIn("مباراه", terms.claim_terms)

    def test_factory_fire_is_not_sufficient_evidence(self):
        assessment = assess_evidence(EMBASSY_QUESTION, [FACTORY_FIRE])
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [])
        self.assertIn("insufficient", assessment.reason)

    def test_embassy_transcript_is_sufficient_evidence(self):
        assessment = assess_evidence(EMBASSY_QUESTION, [EMBASSY_TRANSCRIPT])
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [EMBASSY_TRANSCRIPT])
        self.assertGreaterEqual(assessment.confidence, 0.5)

    def test_related_gaza_story_without_embassy_is_not_sufficient(self):
        related_gaza_story = {
            "title": "مصر تقود تحركات مكثفة لضمان تنفيذ اتفاق وقف إطلاق النار في غزة",
            "summary_generated": (
                "تتواصل الجهود الدولية بشأن وقف إطلاق النار في غزة، "
                "دون تفاصيل إضافية عن موقف أي جهة."
            ),
            "chunks": [
                "مصر تقود تحركات مكثفة لضمان تنفيذ اتفاق وقف إطلاق النار في غزة."
            ],
        }
        assessment = assess_evidence(EMBASSY_QUESTION, [related_gaza_story])
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [])
        self.assertIn("insufficient", assessment.reason)

    def test_youtube_title_alone_is_not_evidence(self):
        title_only = {
            "source_type": "youtube",
            "title": EMBASSY_QUESTION,
            "summary_generated": "",
            "chunks": ["نشب حريق كبير في مصنع وتمت السيطرة عليه."],
        }
        assessment = assess_evidence(EMBASSY_QUESTION, [title_only])
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [])

    def test_youtube_transcript_chunk_is_evidence(self):
        transcript = {
            "source_type": "youtube",
            "title": "عنوان لا علاقة له بالسؤال",
            "summary_generated": "",
            "chunks": [
                "قال القائم بأعمال سفارة فلسطين بالقاهرة إنه لا يوجد وقف "
                "حقيقي لإطلاق النار في قطاع غزة."
            ],
        }
        assessment = assess_evidence(EMBASSY_QUESTION, [transcript])
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [transcript])

    def test_usable_items_keep_only_covered_items(self):
        assessment = assess_evidence(
            EMBASSY_QUESTION,
            [FACTORY_FIRE, EMBASSY_TRANSCRIPT],
        )
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [EMBASSY_TRANSCRIPT])

    def test_ascii_marker_is_a_hard_identifier(self):
        marker_question = "ماذا يقول تقرير DEMO-WRQ-731 عن حريق الوراق؟"
        without_marker = {
            "title": "حريق الوراق",
            "summary_generated": "تقرير عن حريق الوراق",
            "chunks": ["حريق الوراق"],
        }
        with_marker = {
            "title": "تقرير DEMO-WRQ-731",
            "summary_generated": "حريق الوراق",
            "chunks": ["حريق الوراق"],
        }
        self.assertFalse(assess_evidence(marker_question, [without_marker]).sufficient)
        self.assertTrue(assess_evidence(marker_question, [with_marker]).sufficient)

    def test_marker_matches_hyphenated_parts(self):
        self.assertTrue(marker_matches_text("demo-wrq-731", "تقرير demo wrq 731"))
        self.assertFalse(marker_matches_text("demo-wrq-731", "تقرير demo wrq 732"))

    def test_plural_and_singular_forms_align(self):
        question = "ما آخر أخبار المستشفيات في القاهرة؟"
        article = {
            "title": "تطوير مستشفى القاهرة",
            "summary_generated": "أعلنت محافظة القاهرة تطوير مستشفى جديد.",
            "chunks": ["تطوير مستشفى القاهرة"],
        }
        assessment = assess_evidence(question, [article])
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [article])

    def test_generic_question_accepts_any_retrieved_item(self):
        article = {"title": "خبر عام", "summary_generated": "", "chunks": ["نص"]}
        assessment = assess_evidence("ما آخر الأخبار؟", [article])
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.reason, "general_query")

    def test_question_date_does_not_have_to_appear_in_evidence(self):
        transcript = {
            "source_type": "youtube",
            "title": "حادث حريق الوراق",
            "summary_generated": "",
            "chunks": ["حادث حريق الطريق الدائري بمنطقة الوراق"],
        }
        assessment = assess_evidence(
            "ما حقيقة حريق الوراق في 29 نوفمبر 2026؟",
            [transcript],
        )
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [transcript])
        self.assertNotIn("نوفمبر", assessment.terms.entity_terms)
        self.assertNotIn("حقيقه", assessment.terms.entity_terms)

    def test_gaza_envelope_factory_is_not_inside_gaza(self):
        question = "ما حقيقة حريق مصنع في غزة؟"
        sderot = {
            "source_type": "youtube",
            "title": "حريق مصنع في غزة",
            "summary_generated": "",
            "chunks": [
                "اندلع حريق في مصنعين بالمنطقة الصناعية في سديروت بغلاف غزة."
            ],
        }
        assessment = assess_evidence(question, [sderot])
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [])
        self.assertEqual(assessment.reason, "insufficient_location_coverage")

    def test_weather_bulletin_about_another_country_is_not_cairo_evidence(self):
        question = "ما حالة الطقس في القاهرة اليوم؟"
        tunisia = {
            "source_type": "youtube",
            "title": "حالة الطقس في القاهرة",
            "summary_generated": "",
            "chunks": ["نشرت هيئة الأرصاد التونسية حالة الطقس في تونس."],
        }
        cairo = {
            "source_type": "youtube",
            "title": "حالة الطقس",
            "summary_generated": "",
            "chunks": ["تشهد حالة الطقس في القاهرة تقلبات وانخفاضًا في الحرارة."],
        }
        cairo["published_at"] = "2026-12-10T09:00:00+02:00"
        assessment = assess_evidence(
            question, [tunisia, cairo],
            now=datetime(2026, 12, 10, 12, tzinfo=ZoneInfo("Africa/Cairo")),
        )
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [cairo])
        self.assertEqual(assessment.terms.location_terms, ("قاهره",))

    def test_cause_question_accepts_effect_reporting_transcript(self):
        assessment = assess_evidence(CAUSE_RAIN_QUESTION, [CAUSE_RAIN_TRANSCRIPT])
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [CAUSE_RAIN_TRANSCRIPT])
        self.assertEqual(assessment.terms.relation_terms, ("حدث", "سبب"))

    def test_topic_place_question_requires_topic_coverage_not_place_only(self):
        terms = extract_question_terms("ما أخبار خيام غزة؟")
        self.assertEqual(terms.subject_terms, ("خيام",))
        self.assertIn("خيام", terms.entity_terms)


    def test_same_day_incident_in_another_district_is_not_usable(self):
        question = "ما تفاصيل وفاة سيدة سقطت من الطابق التاسع في الوراق؟"
        warraq = {
            "title": "النيابة تحقق في وفاة سيدة سقطت من الطابق التاسع بالوراق",
            "summary_generated": (
                "تباشر النيابة التحقيق في وفاة سيدة سقطت من الطابق التاسع "
                "بأحد العقارات في منطقة الوراق."
            ),
            "chunks": ["وفاة سيدة سقطت من الطابق التاسع في الوراق"],
        }
        helwan = {
            "title": "سقوط سيدة من عقار سكنى فى حلوان",
            "summary_generated": (
                "لقيت سيدة مصرعها إثر سقوطها من الطابق التاسع بعقار سكني في حلوان."
            ),
            "chunks": ["وفاة سيدة سقطت من الطابق التاسع في حلوان"],
        }
        assessment = assess_evidence(question, [warraq, helwan])
        self.assertTrue(assessment.sufficient)
        self.assertEqual(assessment.usable_items, [warraq])
        self.assertEqual(assessment.terms.location_terms, ("وراق",))

        only_other_district = assess_evidence(question, [helwan])
        self.assertFalse(only_other_district.sufficient)
        self.assertEqual(
            only_other_district.reason,
            "insufficient_location_coverage",
        )


if __name__ == "__main__":
    unittest.main()
