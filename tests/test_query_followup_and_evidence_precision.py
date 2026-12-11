"""Regression tests for follow-up classification and strict evidence binding.

These cover failures observed in live probes: a conjunction-prefixed domain
switch being rejected as an incomplete question, a source that says it has no
news about a place being cited as evidence, a role-grounding guard replacing a
detail answer, and a transfer article about another player being used for the
asked player's transfer.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.arabic_query import (
    classify_incomplete_query,
    classify_news_domain,
    is_broad_domain_request,
)
from src.query_router import (
    is_conversational_followup,
    route_query_fast_path,
)
from src.rag_engine import _build_role_grounded_answer
from src.rag_evidence_assessment import assess_evidence, extract_question_terms


class DomainFollowupClassificationTests(unittest.TestCase):
    def test_conjunction_prefixed_domain_question_is_complete(self):
        query = "وماذا عن الاقتصاد؟"
        self.assertEqual(classify_incomplete_query(query), (None, None))
        self.assertEqual(classify_news_domain(query), "economy")
        self.assertTrue(is_broad_domain_request(query))

    def test_domain_switch_after_non_domain_history_is_a_valid_followup(self):
        history = [
            {"role": "user", "content": "ما آخر أخبار أسوان؟"},
            {"role": "assistant", "content": "ملخص أخبار أسوان."},
        ]
        for query in ("وماذا عن الاقتصاد؟", "والاقتصاد؟"):
            with self.subTest(query=query):
                self.assertTrue(is_conversational_followup(query, history))
                routed = route_query_fast_path(query, history=history)
                self.assertIsNotNone(routed)
                self.assertEqual(routed.intent, "news_search")
                self.assertEqual(routed.domain, "economy")
                self.assertEqual(routed.category, "اقتصاد")
                self.assertTrue(routed.broad_domain)


class AbsenceOnlyEvidenceTests(unittest.TestCase):
    def test_source_that_says_it_has_no_news_about_a_place_is_rejected(self):
        negative = {
            "source_type": "youtube",
            "source_id": "yt-negative",
            "title": "نشرة أخبار",
            "chunks": ["لا توجد أخبار مباشرة عن أسوان في هذا الفيديو."],
        }
        result = assess_evidence("هل توجد أخبار عن أسوان؟", [negative])
        self.assertFalse(result.sufficient)
        self.assertEqual(result.reason, "absence_only_mention")

    def test_substantive_location_report_is_still_accepted(self):
        positive = {
            "source_type": "newspaper",
            "article_id": 11,
            "title": "أمطار غزيرة في أسوان",
            "chunks": [
                "شهدت محافظة أسوان أمطاراً غزيرة أدت إلى إغلاق طريق زراعي مؤقتاً."
            ],
        }
        result = assess_evidence("هل توجد أخبار عن أسوان؟", [positive])
        self.assertTrue(result.sufficient)

    def test_absence_phrase_does_not_hide_a_later_substantive_mention(self):
        mixed = {
            "source_type": "newspaper",
            "article_id": 12,
            "title": "تغطية أسوان",
            "chunks": [
                "لا توجد أخبار قديمة عن أسوان في الأرشيف. شهدت أسوان أمطاراً غزيرة أغلقت طريقاً زراعياً."
            ],
        }
        result = assess_evidence("هل توجد أخبار عن أسوان؟", [mixed])
        self.assertTrue(result.sufficient)

    def test_numeric_weather_list_is_not_news_about_the_location(self):
        weather_list = {
            "source_type": "youtube",
            "source_id": "yt-weather-list",
            "title": "نشرة حالة الطقس ودرجات الحرارة",
            "chunks": [
                "الاسماعيليه 21، 11 مطروح 18، 12 شرم الشيخ 24، 17 اسوان 25، 14."
            ],
        }
        result = assess_evidence("ما آخر أخبار أسوان؟", [weather_list])
        self.assertFalse(result.sufficient)
        self.assertEqual(result.reason, "passing_incidental_mention")

    def test_substantive_video_report_about_the_location_is_accepted(self):
        report = {
            "source_type": "youtube",
            "source_id": "yt-aswan-report",
            "title": "تقرير عن أسوان",
            "chunks": [
                "شهدت محافظة أسوان أمطاراً غزيرة أدت إلى إغلاق طريق زراعي مؤقتاً."
            ],
        }
        result = assess_evidence("ما آخر أخبار أسوان؟", [report])
        self.assertTrue(result.sufficient)


class IncidentDetailEvidenceTests(unittest.TestCase):
    def test_religious_ruling_about_a_fire_is_not_fire_detail_reporting(self):
        question = "ما تفاصيل حريق الوراق؟"
        religious = {
            "source_type": "newspaper",
            "article_id": 21,
            "title": "«حريق دائري الوراق».. هل المتوفي حرقا يعد شهيدا وهل يكفن بدون غسل؟",
            "summary_generated": (
                "أثار حريق الطريق الدائري في منطقة الوراق تساؤلات حول الأحكام "
                "الشرعية المتعلقة بمن يموت في حوادث الحريق. أوضحت دار الإفتاء أن "
                "من يموت في الحريق يعد شهيداً، وأن الحكم يتوقف على حالة الجثمان."
            ),
            "chunks": [
                "أثار حريق الطريق الدائري في منطقة الوراق تساؤلات حول الأحكام الشرعية. "
                "أوضحت دار الإفتاء أن من يموت في الحريق يعد شهيداً، وإذا كان الجثمان "
                "يتضرر من مجرد ملامسة الماء بسبب شدة تفحم الجسد فينتقل الحكم إلى التيمم."
            ],
        }
        result = assess_evidence(question, [religious])
        self.assertFalse(result.sufficient)
        self.assertEqual(result.reason, "insufficient_incident_reporting")

    def test_direct_fire_reporting_satisfies_a_detail_question(self):
        question = "ما تفاصيل حريق الوراق؟"
        report = {
            "source_type": "newspaper",
            "article_id": 22,
            "title": "اندلاع حريق على الطريق الدائري في الوراق",
            "chunks": [
                "اندلع حريق في سيارة وقود على الطريق الدائري بمنطقة الوراق، "
                "وسيطرت قوات الحماية المدنية على النيران دون إصابات."
            ],
        }
        result = assess_evidence(question, [report])
        self.assertTrue(result.sufficient)

    def test_role_guard_does_not_replace_an_incident_detail_answer(self):
        dubious = {
            "source_type": "newspaper",
            "article_id": 23,
            "title": "حريق الوراق",
            "summary_generated": "توفي شخص في حريق الوراق.",
            "chunks": ["توفي شخص في حريق الوراق."],
        }
        self.assertIsNone(
            _build_role_grounded_answer("ما تفاصيل حريق الوراق؟", [dubious], 5)
        )

    def test_role_guard_still_protects_an_incident_about_roles(self):
        incident = {
            "source_type": "newspaper",
            "article_id": 24,
            "title": "تجديد حبس المتهمة في واقعة وفاة زوجها",
            "summary_generated": (
                "قررت جهات التحقيق تجديد حبس المتهمة في واقعة وفاة زوجها ونجليها "
                "على ذمة التحقيقات."
            ),
            "chunks": [
                "قررت جهات التحقيق تجديد حبس المتهمة في واقعة وفاة زوجها ونجليها "
                "على ذمة التحقيقات."
            ],
        }
        answer = _build_role_grounded_answer(
            "وفاة زوجها المحامي ونجليها", [incident], 5
        )
        self.assertIsNotNone(answer)
        self.assertIn("المتهمة", answer)
        self.assertIn("على ذمة التحقيقات", answer)


class TransferClaimBindingTests(unittest.TestCase):
    def test_transfer_question_treats_transfer_as_a_claim(self):
        terms = extract_question_terms("ما آخر أخبار انتقال محمد صلاح؟")
        self.assertEqual(terms.claim_terms, ("انتقال",))
        self.assertEqual(terms.entity_terms, ("محمد", "صلاح"))

    def test_another_players_transfer_is_not_evidence_for_asked_player(self):
        article = {
            "source_type": "newspaper",
            "article_id": 31,
            "title": "طرابزون سبور يستهدف ضم فان دايك في يناير",
            "summary_generated": (
                "نادي طرابزون سبور التركي يسعى لضم الهولندي فيرجيل فان دايك، "
                "بينما يسعى محمد صلاح للتواصل مع فان دايك لإقناعه بالانتقال "
                "إلى الدوري التركي."
            ),
            "chunks": [
                "نادي طرابزون سبور يسعى لضم فان دايك. بينما يسعى محمد صلاح "
                "للتواصل مع فان دايك لإقناعه بالانتقال إلى الدوري التركي."
            ],
        }
        result = assess_evidence("ما آخر أخبار انتقال محمد صلاح؟", [article])
        self.assertFalse(result.sufficient)
        self.assertEqual(result.reason, "transfer_claim_subject_mismatch")

    def test_asked_players_own_transfer_is_accepted(self):
        article = {
            "source_type": "newspaper",
            "article_id": 32,
            "title": "محمد صلاح يقترب من الانتقال إلى الدوري السعودي",
            "chunks": [
                "محمد صلاح يقترب من الانتقال إلى الدوري السعودي بعد مفاوضات مع ناديه."
            ],
        }
        result = assess_evidence("ما آخر أخبار انتقال محمد صلاح؟", [article])
        self.assertTrue(result.sufficient)

    def test_another_subject_possessive_transfer_near_name_is_rejected(self):
        # Live failure shape: the asked player is named directly before another
        # coordinated name, and the transfer word is a possessive referring to
        # that other subject ("احتمال انتقاله"). Proximity alone is not binding.
        article = {
            "source_type": "newspaper",
            "article_id": 33,
            "title": "طرابزون سبور يستهدف ضم فيرجيل فان دايك قائد ليفربول",
            "summary_generated": (
                "قد يجد فان دايك نفسه مجددا بجوار زملائه السابقين في ليفربول، "
                "محمد صلاح وفابينيو، في ظل احتمال انتقاله إلى طرابزون سبور."
            ),
            "chunks": [
                "قد يجد فان دايك نفسه مجددا بجوار زملائه السابقين في ليفربول، "
                "محمد صلاح وفابينيو، في ظل احتمال انتقاله إلى طرابزون سبور."
            ],
        }
        result = assess_evidence("ما آخر أخبار انتقال محمد صلاح؟", [article])
        self.assertFalse(result.sufficient)
        self.assertEqual(result.reason, "transfer_claim_subject_mismatch")


if __name__ == "__main__":
    unittest.main()
