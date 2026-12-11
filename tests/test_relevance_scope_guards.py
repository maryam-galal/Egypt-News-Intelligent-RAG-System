"""Focused regression tests for instrument, institution, entity, and grounding guards.

These reproduce the live failures observed on 2026-12-10:
- gold stories contaminating USD answers (and vice versa),
- foreign health ministries contaminating an Egyptian health query,
- a bank-rate video passing as Al Ahly club news,
- a single Barcelona mention in a 522-chunk talk show passing as club coverage,
- an intraday gold range reporting its opening instead of closing value,
- a supported, cited answer being replaced by a discovery approval merely
  because it denied a location sub-claim.
"""
from __future__ import annotations

import json
import unittest
from datetime import date, datetime, timezone
from io import BytesIO
from unittest.mock import patch

from src.query_router import RoutedQuery
from src.rag_engine import (
    _adaptive_recency_disclosure,
    _build_gold_price_answer,
    _build_partial_evidence_fallback,
    _execute_answer_question_with_rag,
    _filter_finance_instrument_rows,
    _filter_foreign_institution_noise,
    _gold_price_item_evidence,
    _gold_range_closing_prices,
    _item_matches_domain,
    _strip_answer_metadata,
    _unsupported_location_claims,
)
from src.rag_evidence_assessment import (
    _strip_nonclub_ahly_references,
    assess_evidence,
)


def _row(
    article_id: int,
    title: str,
    chunk: str,
    *,
    source_type: str = "newspaper",
    summary: str = "",
) -> dict:
    return {
        "article_id": article_id,
        "source_type": source_type,
        "source_id": f"source-{article_id}",
        "canonical_url": f"https://example.invalid/{article_id}",
        "source_name": "اختبار",
        "category": "يوتيوب" if source_type == "youtube" else "اقتصاد",
        "tone": "خبري موضوعي",
        "governorate": None,
        "title": title,
        "summary_generated": summary,
        "chunks": [chunk],
        "published_at": "2026-12-09T10:00:00+02:00",
        "score": 1.0,
    }


class FinanceInstrumentFilterTests(unittest.TestCase):
    def setUp(self):
        self.gold_only = _row(
            1,
            "سعر الذهب اليوم في مصر.. ارتفاع عيار 21",
            "سجل الذهب عيار 21 نحو 5955 جنيها للجرام.",
        )
        self.gold_primary_dollar_driver = _row(
            2,
            "آي صاغة: صعود الأوقية والدولار يدعم القيمة النظرية للذهب محليا",
            "ارتفع سعر الذهب مع صعود الدولار والأوقية.",
        )
        self.usd_only = _row(
            3,
            "سعر الدولار اليوم في البنوك.. تعرف على سعر العملة الأمريكية",
            "سجل سعر الدولار أمام الجنيه 54.05 جنيه للشراء.",
        )
        self.usd_bank_video = _row(
            4,
            "مفاجأة.. سعر الدولار مقابل الجنيه في 10 بنوك",
            "سعر الدولار في البنك الأهلي المصري 54 جنيها للشراء.",
            source_type="youtube",
        )
        self.unrelated = _row(
            5,
            "أسعار البنزين والسولار ترتفع اليوم",
            "زاد سعر لتر البنزين 92 إلى 24 جنيها.",
        )
        self.rows = [
            self.gold_only,
            self.gold_primary_dollar_driver,
            self.usd_only,
            self.usd_bank_video,
            self.unrelated,
        ]

    def test_usd_question_drops_gold_primary_stories(self):
        kept = _filter_finance_instrument_rows(
            "ما آخر أخبار أسعار الدولار في مصر؟", self.rows
        )
        self.assertEqual(
            [row["article_id"] for row in kept],
            [3, 4],
        )

    def test_gold_question_drops_usd_primary_stories(self):
        kept = _filter_finance_instrument_rows(
            "ما آخر أخبار أسعار الذهب في مصر؟", self.rows
        )
        self.assertEqual(
            [row["article_id"] for row in kept],
            [1, 2],
        )

    def test_combined_gold_and_usd_question_is_not_filtered(self):
        kept = _filter_finance_instrument_rows(
            "أسعار الذهب والدولار اليوم في مصر", self.rows
        )
        self.assertEqual(kept, self.rows)


class InstitutionScopeTests(unittest.TestCase):
    def test_foreign_health_ministries_are_rejected_for_egyptian_health_query(self):
        egypt = _row(
            10,
            "الصحة تحذر من الإفراط في جلسات الاستنشاق للأطفال",
            "أعلنت وزارة الصحة المصرية عن تحذير جديد.",
            summary="وزارة الصحة المصرية",
        )
        iraq = _row(
            11,
            "وزارة الصحة تطلق مبادرة زراعة القرنية",
            "وزارة الصحة العراقية بالتعاون مع مستشفى الكوثر في بغداد.",
            source_type="youtube",
        )
        saudi = _row(
            12,
            "ممرضات وزارة الصحة السعودية",
            "ممرضات وزارة الصحة السعودية يشاركن في برنامج تدريبي.",
            source_type="youtube",
        )
        gaza = _row(
            13,
            "كارثة إنسانية في قطاع غزة",
            "القطاع الصحي في غزة يعاني من نقص الوقود.",
            source_type="youtube",
        )
        kept = _filter_foreign_institution_noise(
            "ما آخر أخبار وزارة الصحة؟", [egypt, iraq, saudi, gaza]
        )
        self.assertEqual([row["article_id"] for row in kept], [10])

    def test_explicit_foreign_health_query_is_left_untouched(self):
        iraq = _row(
            11,
            "وزارة الصحة تطلق مبادرة زراعة القرنية",
            "وزارة الصحة العراقية بالتعاون مع مستشفى الكوثر في بغداد.",
            source_type="youtube",
        )
        rows = [iraq]
        self.assertEqual(
            _filter_foreign_institution_noise(
                "ما آخر أخبار وزارة الصحة العراقية؟", rows
            ),
            rows,
        )


class SportsEntityGuardTests(unittest.TestCase):
    def test_bank_rate_video_is_not_al_ahly_club_evidence(self):
        bank_video = _row(
            20,
            "سعر الدولار اليوم في البنك الأهلي المصري",
            "سجل سعر الدولار اليوم في البنك الأهلي المصري 54 جنيها للشراء.",
            source_type="youtube",
        )
        bank_video["total_article_chunks"] = 100
        bank_video["matched_chunk_count"] = 10
        assessment = assess_evidence("ما آخر أخبار النادي الأهلي؟", [bank_video])
        self.assertFalse(assessment.sufficient)
        self.assertNotIn("اهلي", _strip_nonclub_ahly_references(bank_video["chunks"][0]))

    def test_real_club_video_still_passes(self):
        club_video = _row(
            21,
            "الأهلي يستعد لمواجهة أسكو دي كارا",
            "واصل النادي الأهلي تدريباته استعدادا لمواجهة أسكو دي كارا في الكونفدرالية.",
            source_type="youtube",
        )
        club_video["total_article_chunks"] = 60
        club_video["matched_chunk_count"] = 6
        assessment = assess_evidence("ما آخر أخبار النادي الأهلي؟", [club_video])
        self.assertTrue(assessment.sufficient)

    def test_single_barcelona_mention_in_long_talk_show_is_rejected(self):
        talk_show = _row(
            30,
            "ناصر يكشف كواليس قضية مرتضى منصور",
            "بقى ريال مدريد وبرشلونه يا معلم.",
            source_type="youtube",
        )
        talk_show["total_article_chunks"] = 522
        talk_show["matched_chunk_count"] = 1
        assessment = assess_evidence("ما آخر أخبار نادي برشلونة؟", [talk_show])
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.reason, "passing_incidental_mention")


class ForeignEventAttributionTests(unittest.TestCase):
    def test_minya_tornado_title_attributed_to_china_is_rejected(self):
        video = _row(
            50,
            "🔥 المنيا 40°C والصين تواجه إعصار دولفين! 🚨 تحذيرات عاجلة للطقس المتطرف",
            "40 درجة؟ وماذا عن إعصار دولفين الذي يهدد سواحل الصين الشرقية.",
            source_type="youtube",
        )
        video["chunks"] = [
            "[7520-13280 ms][unknown][unknown speaker] 40 درجة؟ وماذا عن إعصار دولفين الذي يهدد",
            "[23280-28240 ms][unknown][unknown speaker] لمواجهة إعصار دولفين المدمر.",
            "[25600-31680 ms][unknown][unknown speaker] اليوم، الإعصار يتجه نحو سواحلها الشرقية",
            "[30000-35000 ms][unknown][unknown speaker] المنيا تشهد حرارة مرتفعة تصل إلى 40 درجة.",
        ]
        assessment = assess_evidence("هل حدث إعصار في محافظة المنيا؟", [video])
        self.assertFalse(assessment.sufficient)
        self.assertEqual(assessment.reason, "foreign_event_title_mismatch")

    def test_egyptian_tornado_title_is_not_rejected_by_foreign_guard(self):
        video = _row(
            51,
            "إعصار يضرب المنيا.. تحذيرات عاجلة",
            "ضرب إعصار محافظة المنيا اليوم وأسفر عن أضرار مادية.",
            source_type="youtube",
        )
        assessment = assess_evidence("هل حدث إعصار في محافظة المنيا؟", [video])
        self.assertTrue(assessment.sufficient)


class LocationClaimGuardTests(unittest.TestCase):
    def test_unsupported_cairo_claim_is_detected(self):
        evidence = "احتفى البرنامج بمرور عام على افتتاح المتحف المصري الكبير."
        self.assertEqual(
            _unsupported_location_claims(
                "يقع المتحف المصري الكبير في القاهرة، وليس في أسوان.",
                evidence,
            ),
            {"القاهرة"},
        )

    def test_supported_giza_claim_is_not_flagged(self):
        evidence = "يقع المتحف المصري الكبير في الجيزة بالقرب من الأهرامات."
        self.assertEqual(
            _unsupported_location_claims(
                "يقع المتحف المصري الكبير في الجيزة.",
                evidence,
            ),
            set(),
        )

    def test_partial_fallback_strips_chunk_metadata_header(self):
        row = _row(
            60,
            "أسعار الدولار أمام الجنيه اليوم",
            "",
            summary=(
                "[المصدر: القاهرة 24 | القسم: اقتصاد | التاريخ: 2026-12-06 | "
                "الكيانات: البنك المركزي] سجل سعر الدولار 54.05 جنيه للشراء."
            ),
        )
        fallback = _build_partial_evidence_fallback(
            "ما آخر أخبار أسعار الدولار؟", [row], 1
        )
        self.assertIsNotNone(fallback)
        self.assertNotIn("[المصدر:", fallback["answer"])


class DomainOverviewGuardTests(unittest.TestCase):
    def test_fuel_price_video_is_rejected_from_social_overview(self):
        video = _row(
            70,
            "الحكومة المصرية ترفع أسعار الوقود بنسبة 10٪",
            "الغلاء قد يطال قطاعات النقل والمخبوزات، ووزارة التموين تدعم رغيف الخبز.",
            source_type="youtube",
        )
        self.assertFalse(_item_matches_domain(video, "society"))

    def test_social_policy_story_is_kept(self):
        article = _row(
            71,
            "وزيرة التضامن تبحث تعزيز حماية الأطفال",
            "بحثت وزيرة التضامن مع هيئة إنقاذ الطفولة برامج دعم الأسر الأولى بالرعاية.",
        )
        self.assertTrue(_item_matches_domain(article, "society"))


class AnswerMetadataGuardTests(unittest.TestCase):
    def test_metadata_bracket_is_removed_but_citation_survives(self):
        answer = (
            "• <strong>[2] القاهرة 24:</strong> "
            "[المصدر: القاهرة 24 | القسم: اقتصاد | الكيانات: البنك المركزي]"
            "<br/><br/>• <strong>[3] مصراوي:</strong> سعر الدولار 54.05 جنيه."
        )
        cleaned = _strip_answer_metadata(answer)
        self.assertNotIn("[المصدر:", cleaned)
        self.assertNotIn("[2]", cleaned)
        self.assertIn("[3]", cleaned)
        self.assertIn("54.05", cleaned)

    def test_plain_citation_is_not_stripped(self):
        self.assertEqual(
            _strip_answer_metadata("سعر الدولار 54.05 جنيه [1]"),
            "سعر الدولار 54.05 جنيه [1]",
        )


class LatestNewsRecencyTests(unittest.TestCase):
    def test_adaptive_expansion_discloses_latest_verified_date(self):
        note = _adaptive_recency_disclosure(
            "ما آخر أخبار الإسكندرية؟",
            [7, 30, 90, None],
            [{"window_days": 30, "retrieved": 3, "sufficient": True}],
            [{"published_at": "2026-11-24T23:34:04+02:00"}],
        )
        self.assertIn("آخر 7 أيام", note)
        self.assertIn("24 نوفمبر", note)
        self.assertIn("أحدث", note)

    def test_no_disclosure_without_adaptive_expansion(self):
        self.assertEqual(
            _adaptive_recency_disclosure(
                "ما آخر أخبار الإسكندرية؟", [7, 30], [], []
            ),
            "",
        )


class GoldRangeTests(unittest.TestCase):
    def test_intraday_range_reports_closing_value(self):
        text = (
            "شهد سعر الذهب عيار 21 ارتفاعاً خلال تعاملات اليوم، حيث ارتفع سعره "
            "من 5765 جنيهاً إلى 5840 جنيهاً. سجل الذهب عيار 24 سعره 6674 جنيهاً."
        )
        self.assertEqual(_gold_range_closing_prices(text).get(21), 5840)
        item = {
            "article_id": 40,
            "source_type": "newspaper",
            "title": "ارتفاع سعر الذهب عيار 21 بنحو 75 جنيها للجرام",
            "summary_generated": text,
            "chunks": [text],
            "published_at": "2026-12-03T10:00:00+02:00",
        }
        evidence = _gold_price_item_evidence(item)
        self.assertIsNotNone(evidence)
        self.assertEqual(evidence["carat_prices"].get(21), 5840)
        answer = _build_gold_price_answer(
            [item],
            requested_window_label="آخر 7 أيام",
            requested_date_to=date(2026, 12, 9),
            now=datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc),
        )
        self.assertIsNotNone(answer)
        self.assertIn("5,840", answer["answer"])


class NoCoverageGateTests(unittest.TestCase):
    QUESTION = "ما تفاصيل المتحف المصري الكبير؟ وهل يقع في أسوان؟"
    ANSWER = (
        "يقع المتحف المصري الكبير في الجيزة بالقرب من أهرامات الجيزة، "
        "وافتُتح رسمياً في نوفمبر 2025. تتضمن تفاصيله قاعات عرض ضخمة "
        "وتمثال رمسيس الثاني. [1] "
        "لم يتم ذكر أي تفاصيل عن أسوان في المصادر المتاحة."
    )

    @staticmethod
    def _gem_row() -> dict:
        return {
            "article_id": 72929,
            "title": '"ويك إند" يحتفي بمرور عام على افتتاح المتحف المصري الكبير',
            "summary_generated": (
                "احتفى برنامج ويك إند بمرور عام على افتتاح المتحف المصري الكبير في الجيزة."
            ),
            "source_name": "ماسبيرو",
            "category": "أخرى",
            "tone": "خبري موضوعي",
            "governorate": None,
            "published_at": "2026-12-08T23:02:05+02:00",
            "canonical_url": "https://www.maspero.eg/tv/2026/12/08/1012515/",
            "source_type": "newspaper",
            "source_id": "https://www.maspero.eg/tv/2026/12/08/1012515/",
            "evidence_start_ms": None,
            "evidence_end_ms": None,
            "discourse_role": None,
            "score": 1.0,
            "chunks": [
                "احتفى برنامج ويك إند بمرور عام على افتتاح المتحف المصري الكبير "
                "في الجيزة، وأشار إلى الإقبال الكبير من الزوار."
            ],
        }

    def test_cited_supported_answer_does_not_become_discovery_approval(self):
        class MockResponse(BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()

        def mock_urlopen(request, timeout=None):
            response = {"choices": [{"message": {"content": self.ANSWER}}]}
            return MockResponse(json.dumps(response).encode("utf-8"))

        routed = RoutedQuery(intent="news_search", original_query=self.QUESTION)
        with patch("src.query_router.route_query", return_value=routed), patch(
            "src.rag_engine.hybrid_retrieve", return_value=[self._gem_row()]
        ), patch(
            "src.rag_engine.get_rag_llm_config",
            return_value={
                "model": "mock",
                "base_url": "https://mock.invalid",
                "api_key": "test",
                "timeout": "1",
            },
        ), patch(
            "src.rag_engine.urllib.request.urlopen", side_effect=mock_urlopen
        ), patch(
            "src.rag_engine._youtube_source_ids_still_eligible", return_value=True
        ):
            result = _execute_answer_question_with_rag(self.QUESTION, top_k=5)

        self.assertFalse(result.get("approval_required"))
        self.assertIsNone(result.get("approval_id"))
        self.assertTrue(result.get("sources"))
        answer = result.get("answer") or ""
        self.assertIn("أسوان", answer)
        # The live failure asserted Cairo, which the cited article never says.
        self.assertNotIn("القاهرة", answer)


if __name__ == "__main__":
    unittest.main()
