"""Generalized acceptance and regression tests for Arabic & English RAG behavior.

Covers:
A. Equivalent Arabic economy queries (colloquial & formal)
B. Arabic health queries
C. Education queries
D. Governorate queries (Menoufia)
E. Conversation follow-ups (Hossam Hassan entity preservation & clarification)
F. Requested video & channel resources (Arabic & English)
G. Requested article resources (Arabic & English)
H. Specific facts & time-sensitive questions
I. Adversarial, historical/current, macro/micro, and 5-source diversity cases
"""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from src.arabic_query import (
    classify_news_domain,
    detect_channel_or_publisher,
    detect_resource_intent,
    is_broad_domain_request,
    strip_conversational_framing,
    understand_query,
)
from src.newspaper_on_demand_discovery import _search_queries as np_search_queries
from src.query_router import (
    is_conversational_followup,
    resolve_conversational_followup,
    route_query_fast_path,
)
from src.rag_engine import answer_question_with_rag
from src.rag_evidence_assessment import assess_evidence, extract_question_terms
from src.youtube_on_demand_config import OnDemandDiscoveryConfig
from src.youtube_on_demand_discovery import build_discovery_queries


def _np_item(
    article_id: int,
    source_name: str,
    title: str,
    text: str,
    *,
    published_at: str = "2026-12-10 10:00",
    category: str = "اقتصاد",
    governorate: str | None = None,
    score: float = 108.0,
) -> dict:
    return {
        "article_id": article_id,
        "title": title,
        "summary_generated": text,
        "source_name": source_name,
        "category": category,
        "tone": "خبري موضوعي",
        "governorate": governorate,
        "published_at": published_at,
        "canonical_url": f"https://example.com/news/{article_id}",
        "source_type": "newspaper",
        "source_id": f"https://example.com/news/{article_id}",
        "score": score,
        "chunks": [text],
    }


def _yt_item(
    article_id: int,
    channel: str,
    title: str,
    transcript: str,
    *,
    video_id: str = "vid-1",
    published_at: str = "2026-12-10 12:00",
    start_ms: int = 12000,
    end_ms: int = 24000,
    score: float = 107.0,
) -> dict:
    return {
        "article_id": article_id,
        "title": title,
        "summary_generated": None,
        "source_name": channel,
        "category": "عام",
        "tone": "خبري موضوعي",
        "governorate": None,
        "published_at": published_at,
        "canonical_url": f"https://www.youtube.com/watch?v={video_id}",
        "source_type": "youtube",
        "source_id": video_id,
        "transcript_provenance": "youtube_auto_caption",
        "transcript_language": "ar",
        "evidence_start_ms": start_ms,
        "evidence_end_ms": end_ms,
        "score": score,
        "chunks": [transcript],
        "_timed_chunks": [(transcript, start_ms, end_ms)],
    }


class SemanticArabicQueryUnderstandingTests(unittest.TestCase):
    def test_equivalent_economy_queries_share_semantic_intent(self) -> None:
        queries = (
            "ما وضع مصر الاقتصادي؟",
            "كيف هو الوضع الاقتصادي في مصر؟",
            "عايز أعرف الاقتصاد المصري عامل إيه؟",
            "حدثني عن حالة الاقتصاد المصري في الفترة الأخيرة.",
            "ممكن تقولي أخبار الاقتصاد المصري؟",
            "كيف تسير الأحوال الاقتصادية في مصر؟",
        )
        for q in queries:
            with self.subTest(query=q):
                u = understand_query(q)
                self.assertEqual(u.domain, "economy")
                self.assertTrue(u.broad_domain)
                self.assertGreaterEqual(len(u.search_formulations), 1)
                terms = extract_question_terms(q)
                self.assertNotIn("اعرف", terms.subject_terms)
                self.assertNotIn("عامل", terms.subject_terms)
                self.assertNotIn("تسير", terms.subject_terms)
                self.assertNotIn("فتره", terms.subject_terms)

    def test_health_and_education_queries_strip_conversational_framing(self) -> None:
        health_queries = (
            "ما آخر أخبار الصحة في مصر؟",
            "إيه أهم المشاكل الصحية اللي بتواجه المصريين؟",
            "ما أبرز التحديات التي تواجه القطاع الصحي المصري؟",
        )
        for q in health_queries:
            with self.subTest(query=q):
                self.assertEqual(classify_news_domain(q), "health")
                self.assertTrue(is_broad_domain_request(q))
                terms = extract_question_terms(q)
                self.assertNotIn("بتواجه", terms.subject_terms)
                self.assertNotIn("المصريين", terms.subject_terms)

        edu_queries = (
            "ما أبرز القضايا المتعلقة بالتعليم في مصر؟",
            "إيه أهم مشاكل التعليم في مصر؟",
            "ما آخر تطورات التعليم المصري؟",
        )
        for q in edu_queries:
            with self.subTest(query=q):
                self.assertEqual(classify_news_domain(q), "society")
                self.assertTrue(is_broad_domain_request(q))
                u = understand_query(q)
                self.assertTrue(any("التعليم" in f for f in u.search_formulations))
                cleaned = strip_conversational_framing(q)
                self.assertNotIn("القضايا بالتعليم", cleaned)
                terms = extract_question_terms(q)
                self.assertNotIn("متعلقه", terms.subject_terms)


class ResourceIntentAndChannelTests(unittest.TestCase):
    def test_video_requests_arabic_and_english(self) -> None:
        cases = (
            ("هاتلي فيديوهات بتشرح الوضع الاقتصادي في مصر.", "video", "explanation", None),
            ("عايز فيديوهات عن مشاكل التعليم في مصر.", "video", "general", None),
            ("ما أبرز فيديوهات إكسترا نيوز عن غزة؟", "video", "general", "إكسترا نيوز"),
            ("Find videos explaining Egypt's economic situation.", "video", "explanation", None),
        )
        for q, exp_type, exp_sub, exp_channel in cases:
            with self.subTest(query=q):
                src_type, subintent, channel = detect_resource_intent(q)
                self.assertEqual(src_type, exp_type)
                self.assertEqual(subintent, exp_sub)
                self.assertEqual(channel, exp_channel)
                routed = route_query_fast_path(q)
                self.assertIsNotNone(routed)
                self.assertEqual(routed.requested_source_type, "video")
                self.assertEqual(routed.channel_or_publisher, exp_channel)

    def test_article_requests_arabic_and_english(self) -> None:
        cases = (
            "هاتلي مقالات عن الاقتصاد المصري.",
            "ابحث عن تقارير صحفية عن التعليم في مصر.",
            "Show me newspaper reports about healthcare in Egypt.",
        )
        for q in cases:
            with self.subTest(query=q):
                src_type, _, _ = detect_resource_intent(q)
                self.assertEqual(src_type, "article")
                routed = route_query_fast_path(q)
                self.assertIsNotNone(routed)
                self.assertEqual(routed.requested_source_type, "article")

    def test_video_request_enforces_youtube_only_retrieval(self) -> None:
        yt_video = _yt_item(
            201,
            "إكسترا نيوز",
            "تغطية إكسترا نيوز لتطورات غزة",
            "قال مراسل إكسترا نيوز إن الأوضاع الإنسانية في غزة تشهد تطورات متسارعة خلال الساعات الأخيرة.",
            video_id="vid-gaza-1",
            start_ms=45000,
            end_ms=58000,
        )
        with (
            patch("src.rag_engine.hybrid_retrieve", return_value=[yt_video]) as mock_ret,
            patch("src.rag_engine._youtube_archive_window_note", return_value=""),
            patch("src.rag_engine._youtube_source_ids_still_eligible", return_value=True),
            patch("src.rag_engine.urllib.request.urlopen") as mock_llm,
        ):
            mock_llm.return_value.__enter__.return_value.read.return_value = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "• [1] إكسترا نيوز: أوضح مراسل القناة أن الأوضاع الإنسانية في غزة تشهد تطورات متسارعة."
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            result = answer_question_with_rag("ما أبرز فيديوهات إكسترا نيوز عن غزة؟")
        self.assertEqual(mock_ret.call_args.kwargs.get("source_types"), ("youtube",))
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["source_type"], "youtube")
        self.assertIn("t=45", result["sources"][0]["timestamp_url"])

    def test_channel_and_education_discovery_queries(self) -> None:
        yt_queries = build_discovery_queries("ما أبرز فيديوهات إكسترا نيوز عن غزة؟", max_queries=2)
        self.assertTrue(any("إكسترا نيوز" in q and "غزة" in q for q in yt_queries))
        edu_queries = build_discovery_queries("عايز فيديوهات عن مشاكل التعليم في مصر.", max_queries=2)
        self.assertTrue(any("التعليم" in q for q in edu_queries))
        np_queries = np_search_queries(
            "ما أبرز القضايا المتعلقة بالتعليم في مصر؟",
            extract_question_terms("ما أبرز القضايا المتعلقة بالتعليم في مصر؟"),
        )
        self.assertTrue(any("التعليم" in q for q in np_queries))


class RelevanceAndFalsePositiveGuardsTests(unittest.TestCase):
    def test_economy_overview_rejects_urabi_revolt_and_polyester_factory(self) -> None:
        urabi_video = _yt_item(
            301,
            "قناة تعليمية",
            "شرح الثورة العرابية والوضع الاقتصادي في عهد الخديوي توفيق - الصف الثالث الثانوي",
            "نتناول في درس التاريخ اليوم الثورة العرابية عام 1881 والوضع الاقتصادي في عهد الخديوي توفيق.",
            video_id="vid-urabi",
        )
        polyester_article = _np_item(
            302,
            "المال",
            "شركة بوليستر تعلن تخفيض ديونها وتنفيذ مشروع مصنع بوليستر جديد",
            "أعلنت شركة بوليستر تخفيض ديون شركة تابعة وبدء مشروع مصنع بوليستر جديد.",
        )
        macro_article = _np_item(
            303,
            "المصري اليوم",
            "البنك المركزي: تراجع التضخم واستقرار سعر الصرف في السوق المصري",
            "أعلن البنك المركزي المصري تراجع معدل التضخم واستقرار سعر الصرف والاحتياطي النقدي.",
        )
        assessment = assess_evidence(
            "ما وضع مصر الاقتصادي؟",
            [urabi_video, polyester_article, macro_article],
        )
        self.assertTrue(assessment.sufficient)
        usable_ids = [item["article_id"] for item in assessment.usable_items]
        self.assertNotIn(301, usable_ids)
        self.assertNotIn(302, usable_ids)
        self.assertIn(303, usable_ids)


class ConversationFollowupTests(unittest.TestCase):
    def test_hossam_hassan_followup_preserves_entity_and_asks_clarification(self) -> None:
        history = [
            {"role": "user", "content": "من هو حسام حسن؟"},
            {"role": "assistant", "content": "حسام حسن هو المدير الفني للمنتخب المصري لكرة القدم."},
        ]
        q2 = "وما علاقته بالقضية التي تحدثت عنها الأخبار؟"
        self.assertTrue(is_conversational_followup(q2, history))
        resolved, used = resolve_conversational_followup(q2, history)
        self.assertTrue(used)
        self.assertIn("حسام حسن", resolved)
        self.assertNotIn("من هو", resolved)

        with (
            patch("src.rag_engine.hybrid_retrieve", return_value=[]),
            patch("src.rag_engine._youtube_archive_window_note", return_value=""),
        ):
            result = answer_question_with_rag(
                q2,
                history=history,
                discovery_config=OnDemandDiscoveryConfig(enabled=False),
                newspaper_discovery=False,
            )
        self.assertTrue(result.get("clarification_required"))
        self.assertIn("حسام حسن", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_what_happened_next_followup_resolves_clean_subject(self) -> None:
        history = [{"role": "user", "content": "من هو حسام حسن؟"}]
        q3 = "ماذا حدث بعد ذلك؟"
        self.assertTrue(is_conversational_followup(q3, history))
        resolved, used = resolve_conversational_followup(q3, history)
        self.assertTrue(used)
        self.assertIn("حسام حسن", resolved)
        self.assertNotIn("من هو", resolved)


class GovernorateAndFiveSourceDiversityTests(unittest.TestCase):
    def test_menoufia_governorate_constraint_preserved(self) -> None:
        routed = route_query_fast_path("هل توجد أخبار عن الخدمات الصحية في محافظة المنوفية؟")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.governorate, "المنوفية")

    def test_five_distinct_sources_returned_when_available(self) -> None:
        items = [
            _np_item(
                400 + i,
                outlet,
                f"الخدمات الصحية في المنوفية {i}",
                f"أعلنت مديرية الصحة في محافظة المنوفية تطوير الخدمات الصحية والمستشفيات رقم {i}.",
                governorate="المنوفية",
                category="صحة",
                score=108.0 - i * 0.1,
            )
            for i, outlet in enumerate(
                ("اليوم السابع", "المصري اليوم", "الشروق", "مصراوي", "القاهرة 24"), start=1
            )
        ]
        with (
            patch("src.rag_engine.hybrid_retrieve", return_value=items),
            patch("src.rag_engine._youtube_archive_window_note", return_value=""),
            patch("src.rag_engine.urllib.request.urlopen") as mock_llm,
        ):
            mock_llm.return_value.__enter__.return_value.read.return_value = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "• [1] اليوم السابع: تطوير الخدمات الصحية في المنوفية.\n"
                                    "• [2] المصري اليوم: دعم المستشفيات في المنوفية.\n"
                                    "• [3] الشروق: قوافل طبية في المنوفية.\n"
                                    "• [4] مصراوي: رفع كفاءة الوحدات الصحية بالمنوفية.\n"
                                    "• [5] القاهرة 24: تجهيز مستشفيات المنوفية."
                                )
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            result = answer_question_with_rag("هل توجد أخبار عن الخدمات الصحية في محافظة المنوفية؟")
        self.assertEqual(len(result["sources"]), 5)
        distinct_ids = {s["article_id"] for s in result["sources"]}
        self.assertEqual(len(distinct_ids), 5)


if __name__ == "__main__":
    unittest.main()
