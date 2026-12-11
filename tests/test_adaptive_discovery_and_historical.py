"""Regression tests for adaptive retrieval, historical events, consent, and newspaper discovery."""
from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from io import BytesIO
from unittest.mock import patch

from src.arabic_query import classify_incomplete_query, understand_query
from src.date_window import (
    historical_event_anchor,
    is_historical_event_reference,
    parse_date_window,
)
from src.newspaper_on_demand_discovery import (
    NewspaperDiscoveryConfig,
    _candidate_is_relevant,
    _publisher_url,
    discover_and_acquire_newspapers,
    should_attempt_newspaper_discovery,
)
from src.query_router import RoutedQuery, route_query_fast_path
from src.rag_engine import (
    CAIRO_TZ,
    RAGResponseCache,
    _DOMAIN_OVERVIEW_GROUPS,
    _arabic_indic_digits,
    _build_domain_overview_answer,
    _build_gold_price_answer,
    _build_president_identity_answer,
    _display_subject,
    _drop_unsupported_historical_identity_claims,
    _execute_answer_question_with_rag_unchecked,
    _has_valid_citation,
    _insufficient_evidence_result,
    _normalized_sql_text,
    _overview_group_for_item,
    _renumber_cited_sources,
    _strip_generated_impact_lines,
    _strip_unsupported_inference,
    _youtube_governorate_alignment,
    _youtube_item_matches_historical_anchor,
)
from src.rag_evidence_assessment import assess_evidence
from src.youtube_on_demand_config import OnDemandDiscoveryConfig
from src.youtube_on_demand_discovery import build_discovery_queries


QUESTION = "مشروع النهر"


def matching_row():
    return {
        "article_id": 701,
        "title": "مشروع النهر يدخل مرحلة التشغيل",
        "summary_generated": "أعلنت الحكومة أن مشروع النهر بدأ التشغيل التجريبي.",
        "source_name": "صحيفة تجريبية",
        "category": "News",
        "tone": "neutral",
        "governorate": None,
        "published_at": "2026-12-01T10:00:00+00:00",
        "canonical_url": "https://paper.example.invalid/river",
        "source_type": "newspaper",
        "source_id": "https://paper.example.invalid/river",
        "evidence_start_ms": None,
        "evidence_end_ms": None,
        "discourse_role": None,
        "score": 1.0,
        "chunks": ["مشروع النهر دخل مرحلة التشغيل التجريبي."],
    }


class MockResponse(BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def _llm_patch(answer: str):
    def mock_urlopen(request, timeout=None):
        response = {"choices": [{"message": {"content": answer}}]}
        return MockResponse(json.dumps(response).encode("utf-8"))

    return patch("src.rag_engine.urllib.request.urlopen", side_effect=mock_urlopen)


class HistoricalEventTests(unittest.TestCase):
    def test_known_event_dates_resolve_to_archive_not_current_year(self):
        for query in ("ثورة 25 يناير", "25 يناير", "أخبار 30 يونيو", "ثورة 30 يونيو"):
            with self.subTest(query=query):
                window = parse_date_window(query)
                self.assertEqual(window.preset, "historical")
                self.assertFalse(window.is_bounded)
                self.assertIsNone(window.date_from)
                self.assertIsNone(window.date_to)
                self.assertTrue(is_historical_event_reference(query))

    def test_explicit_year_is_not_treated_as_a_historical_alias(self):
        window = parse_date_window("25 يناير 2011")
        self.assertEqual(window.preset, "specific")
        self.assertEqual(window.date_from.isoformat(), "2011-01-25")

    def test_bare_historical_date_is_a_complete_question(self):
        intent, reason = classify_incomplete_query("25 يناير")
        self.assertIsNone(intent)
        self.assertIsNone(reason)
        self.assertEqual(understand_query("25 يناير").intent, "specific_news")

    def test_current_event_name_with_future_marker_is_not_historical(self):
        self.assertFalse(is_historical_event_reference("ذكرى ثورة 25 يناير 2027"))

    def test_historical_event_anchor_keeps_the_date_in_the_subject(self):
        self.assertEqual(historical_event_anchor("ثورة 25 يناير"), ("25", "يناير"))
        self.assertEqual(historical_event_anchor("ثورة يناير"), (None, "يناير"))
        self.assertIsNone(historical_event_anchor("ثورة 25 يناير 2011"))

    def test_sql_subject_filter_folds_arabic_variants(self):
        expression = _normalized_sql_text("ac.chunk_text")
        self.assertIn("translate", expression)
        self.assertIn("'أإآةى'", expression)
        self.assertIn("'اااهي'", expression)
        self.assertEqual(_arabic_indic_digits("25"), "٢٥")

    def test_unsupported_inference_clause_is_removed(self):
        answer = (
            "قال المصدر إن ثورة 25 يناير كانت ثورة الإخوان، "
            "مما يشير إلى أنها كانت موجهة ضد حكم الإخوان المسلمين."
        )
        cleaned = _strip_unsupported_inference(answer)
        self.assertIn("ثورة الإخوان", cleaned)
        self.assertNotIn("مما يشير", cleaned)

    def test_youtube_historical_anchor_requires_transcript_not_title(self):
        anchor = historical_event_anchor("ثورة 25 يناير")
        self.assertEqual(anchor, ("25", "يناير"))
        title_only = {
            "source_type": "youtube",
            "title": "سبب قيام ثورة 25 يناير و 30 يونيو",
            "chunks": ["موجودة في وسط الناس ثورة 30/6 هي أعظم ثورة حصلت."],
        }
        transcript_match = {
            "source_type": "youtube",
            "title": "حكاية شعب",
            "chunks": ["وبعد 18 يوم سقط رأس النظام وسجل 25 يناير اسمه في تاريخ مصر."],
        }
        self.assertFalse(
            _youtube_item_matches_historical_anchor(title_only, anchor)
        )
        self.assertTrue(
            _youtube_item_matches_historical_anchor(transcript_match, anchor)
        )

    def test_historical_identity_claim_is_dropped_without_source_support(self):
        retrieved = [
            {
                "source_type": "youtube",
                "source_name": "Ahmed Sapry",
                "chunks": ["ركبوا على الثورة الاخوان اللي بيهدموا أي وطن."],
            },
            {
                "source_type": "newspaper",
                "source_name": "youlyou.com",
                "title": "أحمد عز: 25 يناير ثورة الإخوان.. ومن المستحيل العودة",
                "summary_generated": "",
                "chunks": ["أحمد عز: 25 يناير ثورة الإخوان."],
            },
        ]
        answer = (
            "• <strong>[1]</strong> في الفيديو يوتيوب Ahmed Sapry، "
            "ورد أن ثورة 25 يناير كانت ثورة الإخوان "
            "<strong>[2]</strong> في صحيفة youlyou.com، ذكر أحمد عز أن "
            "ثورة 25 يناير كانت ثورة الإخوان."
        )
        cleaned = _drop_unsupported_historical_identity_claims(
            answer, retrieved, "ثورة 25 يناير"
        )
        self.assertNotIn("Ahmed Sapry", cleaned)
        self.assertIn("youlyou.com", cleaned)
        self.assertIn("[2]", cleaned)

    def test_quoted_historical_identity_claim_is_checked_against_citation(self):
        retrieved = [
            {
                "source_type": "youtube",
                "source_name": "Ahmed Sapry",
                "chunks": ["ركبوا على الثورة الاخوان اللي بيهدموا أي وطن."],
            },
            {
                "source_type": "newspaper",
                "source_name": "youlyou.com",
                "title": "أحمد عز: 25 يناير ثورة الإخوان.. ومن المستحيل العودة",
                "summary_generated": "",
                "chunks": ["أحمد عز: 25 يناير ثورة الإخوان."],
            },
        ]
        answer = (
            '• <strong>[1]</strong> في الفيديو يوتيوب لـ Ahmed Sapry، '
            'تُشير إلى أن ثورة 25 يناير كانت "ثورة الإخوان" '
            "<strong>[2]</strong> في مقال صحيفة youlyou.com، "
            'يشير أحمد عز إلى أن 25 يناير كانت "ثورة الإخوان".'
        )
        cleaned = _drop_unsupported_historical_identity_claims(
            answer, retrieved, "ثورة 25 يناير"
        )
        self.assertNotIn("Ahmed Sapry", cleaned)
        self.assertIn("youlyou.com", cleaned)

    def test_dropped_first_citation_is_renumbered_contiguously(self):
        answer = (
            '• <strong>[2]</strong> في مقال صحيفة youlyou.com، '
            'أشار أحمد عز إلى أن 25 يناير كانت "ثورة الإخوان" '
            "<strong>[3]</strong> في فيديو الملف X، ورد أن ثورة 25 يناير كانت ثورة."
        )
        sources = [
            {"ref_index": 2, "source_name": "youlyou.com", "cited_in_answer": True},
            {"ref_index": 3, "source_name": "الملف X", "cited_in_answer": True},
        ]
        # cited_indices is stale: it still contains the dropped source [1].
        new_answer, new_sources, cited = _renumber_cited_sources(
            answer, sources, [1, 2, 3]
        )
        self.assertIn("<strong>[1]</strong>", new_answer)
        self.assertIn("<strong>[2]</strong>", new_answer)
        self.assertNotIn("[3]", new_answer)
        self.assertEqual([source["ref_index"] for source in new_sources], [1, 2])
        self.assertEqual(cited, [1, 2])

    def test_historical_identity_claim_is_kept_when_source_states_it(self):
        retrieved = [
            {
                "source_type": "newspaper",
                "source_name": "youlyou.com",
                "title": "أحمد عز: 25 يناير ثورة الإخوان",
                "summary_generated": "",
                "chunks": ["أحمد عز: 25 يناير ثورة الإخوان."],
            }
        ]
        answer = (
            "<strong>[1]</strong> ذكر أحمد عز أن ثورة 25 يناير كانت ثورة الإخوان."
        )
        cleaned = _drop_unsupported_historical_identity_claims(
            answer, retrieved, "ثورة 25 يناير"
        )
        self.assertEqual(cleaned, answer)

    def test_identity_claim_guard_does_not_change_non_historical_answers(self):
        retrieved = [
            {
                "source_type": "youtube",
                "source_name": "قناة",
                "chunks": ["ركبوا على الثورة الاخوان."],
            }
        ]
        answer = "تم توضيح أن ثورة 25 يناير كانت ثورة الإخوان. [1]"
        cleaned = _drop_unsupported_historical_identity_claims(
            answer, retrieved, "مشروع النهر"
        )
        self.assertEqual(cleaned, answer)

    def test_generated_impact_label_is_not_prompt_evidence(self):
        text = "الملخص: وردت الواقعة.\nالأثر على مصر: سلبي محتمل\nالدليل: نص الواقعة."
        cleaned = _strip_generated_impact_lines(text)
        self.assertNotIn("الأثر على مصر", cleaned)
        self.assertIn("الدليل", cleaned)

    def test_insufficient_evidence_subject_keeps_original_spelling(self):
        self.assertEqual(
            _display_subject("ثورة 30 يونيو", ["ثوره"]),
            "ثورة 30 يونيو",
        )
        self.assertEqual(
            _display_subject("مشروع النهر", ["مشروع", "نهر"]),
            "مشروع النهر",
        )

    def test_historical_event_discovery_keeps_the_full_event_name(self):
        queries = build_discovery_queries("ثورة 25 يناير")
        self.assertEqual(queries[0], "ثورة 25 يناير")
        self.assertNotEqual(queries[0], "الثورة")

    def test_bare_president_question_ignores_conversation_filters(self):
        history = [
            {"role": "user", "content": "إيه الأخبار؟"},
            {"role": "assistant", "content": "• [1] القاهرة 24 — آخر الأخبار."},
        ]
        routed = route_query_fast_path("من الرئيس؟", history=history)
        self.assertIsNotNone(routed)
        self.assertEqual(routed.intent, "news_search")
        self.assertIsNone(routed.governorate)
        self.assertIsNone(routed.category)
        self.assertIsNone(routed.target_date)

    def test_bare_president_question_is_answered_from_cited_evidence(self):
        rows = [
            {
                "title": "الرئيس السيسي يطلب تقريرا طبيا",
                "summary_generated": "",
                "chunks": ["أعلن الرئيس السيسي توجيهه بتوفير الرعاية."],
            }
        ]
        answer = _build_president_identity_answer("من الرئيس؟", rows, 3)
        self.assertIsNotNone(answer)
        self.assertIn("رئيس مصر", answer)
        self.assertIn("[1]", answer)
        self.assertIsNone(
            _build_president_identity_answer("من الرئيس اللبناني؟", rows, 3)
        )


class AdaptiveRetrievalTests(unittest.TestCase):
    def test_recent_topic_expands_from_seven_to_thirty_days_only_when_needed(self):
        calls: list[int | None] = []

        def fake_retrieve(**kwargs):
            calls.append(kwargs.get("days"))
            return [] if len(calls) == 1 else [matching_row()]

        routed = RoutedQuery(intent="news_search", original_query=QUESTION)
        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
             patch(
                 "src.rag_engine.get_rag_llm_config",
                 return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "t", "timeout": "1"},
             ), \
             _llm_patch("أعلنت الحكومة بدء تشغيل مشروع النهر [1]."):
            result = _execute_answer_question_with_rag_unchecked(QUESTION, top_k=5)

        self.assertEqual(calls[:2], [7, 30])
        self.assertEqual(result["sources"][0]["canonical_url"], matching_row()["canonical_url"])

    def test_event_description_starts_from_thirty_days(self):
        calls: list[int | None] = []
        question = "ما الذي حدث في الإسكندرية بسبب الأمطار الغزيرة؟"
        row = matching_row()
        row.update(
            {
                "article_id": 702,
                "title": "أمطار غزيرة في الإسكندرية",
                "summary_generated": "شهدت الإسكندرية أمطاراً غزيرة بسبب منخفض جوي أدى إلى تجمع المياه في الشوارع.",
                "chunks": ["شهدت الإسكندرية أمطاراً غزيرة بسبب منخفض جوي أدى إلى تجمع المياه في الشوارع."],
                "canonical_url": "https://paper.example.invalid/alex-rain",
            }
        )

        def fake_retrieve(**kwargs):
            calls.append(kwargs.get("days"))
            return [row]

        routed = RoutedQuery(intent="news_search", original_query=question)
        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
             patch(
                 "src.rag_engine.get_rag_llm_config",
                 return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "t", "timeout": "1"},
             ), \
             _llm_patch("شهدت الإسكندرية أمطاراً غزيرة [1]."):
            result = _execute_answer_question_with_rag_unchecked(question, top_k=5)

        self.assertEqual(calls, [30])
        self.assertEqual(result["sources"][0]["canonical_url"], row["canonical_url"])

    def test_explicit_date_suppresses_adaptive_windows(self):
        calls: list[int | None] = []

        def fake_retrieve(**kwargs):
            calls.append(kwargs.get("days"))
            return [matching_row()]

        routed = RoutedQuery(intent="news_search", original_query="مشروع النهر 2026-11-20")
        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
             patch(
                 "src.youtube_consent.create_approval",
                 return_value={"token": "approval-token-1234567890", "id": 1, "status": "pending"},
             ), \
             patch(
                 "src.rag_engine.get_rag_llm_config",
                 return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "t", "timeout": "1"},
             ), \
             _llm_patch("بدأ مشروع النهر في التاريخ المذكور [1]."):
            _execute_answer_question_with_rag_unchecked(
                "مشروع النهر 2026-11-20", top_k=5
            )

        self.assertEqual(calls, [None])


class DomainRoutingAndOverviewAcceptanceTests(unittest.TestCase):
    def test_domain_followups_replace_only_the_domain(self):
        history = [
            {"role": "user", "content": "احوال مصر السياسيه"},
            {"role": "assistant", "content": "ملخص سياسي."},
        ]
        cases = {
            "ماذا عن الاقتصاديه": ("economy", "اقتصاد"),
            "وماذا عن السياسة؟": ("politics", "سياسة"),
            "وماذا عن الاقتصاد؟": ("economy", "اقتصاد"),
            "طب اجتماعياً؟": ("society", "مجتمع"),
            "والرياضة؟": ("sports", "رياضة"),
            "عايزة نفس الملخص بس عن الاقتصاد.": ("economy", "اقتصاد"),
        }
        for query, (domain, category) in cases.items():
            with self.subTest(query=query):
                routed = route_query_fast_path(query, history=history)
                self.assertIsNotNone(routed)
                self.assertEqual(routed.domain, domain)
                self.assertEqual(routed.category, category)
                self.assertTrue(routed.broad_domain)

    def test_specific_topic_question_does_not_inherit_a_domain_constraint(self):
        # "دعم" is an economy keyword, but this is a specific education/disability
        # subject, not a request for an economic overview. Passing domain=economy
        # to retrieval used to filter the transcript chunks down to the single
        # unrelated "دعم" chunk and hide the relevant video.
        routed = route_query_fast_path("دعم الطلاب ذوي الإعاقة")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.category, "تعليم")
        self.assertFalse(routed.broad_domain)
        self.assertIsNone(routed.domain)

    def test_youtube_location_alignment_uses_transcript_text(self):
        transcript = "القاهرة 19، 12 الإسكندرية 19، 13 مع فرص أمطار خفيفة"
        self.assertEqual(
            _youtube_governorate_alignment(transcript, "الإسكندرية"),
            1.0,
        )
        self.assertEqual(
            _youtube_governorate_alignment("أمطار غزيرة على القاهرة", "الإسكندرية"),
            0.0,
        )
        self.assertEqual(_youtube_governorate_alignment(transcript, None), 0.0)

    def test_overview_grouping_is_title_first_not_single_summary_word(self):
        groups = _DOMAIN_OVERVIEW_GROUPS["politics"]
        university_agreement = {
            "title": "رئيس جامعة سوهاج يشهد توقيع اتفاقية مصرية نرويجية للتدريب الطبي",
            "summary_generated": "حضر اللقاء سفير النرويج بالقاهرة وأشاد بالتعاون الجامعي.",
        }
        self.assertEqual(
            _overview_group_for_item(university_agreement, groups),
            "تطورات أخرى",
        )

    def test_overview_is_grouped_cited_complete_and_uses_coherent_video_window(self):
        rows = [
            {
                "article_id": 1,
                "title": "مدبولي يشارك في مؤتمر دولي بالأردن نيابة عن الرئيس",
                "summary_generated": "أعلن رئيس الوزراء مصطفى مدبولي مشاركته في مؤتمر دولي بالأردن نيابة عن الرئيس السيسي.",
                "published_at": "2026-12-07T10:00:00+00:00",
                "canonical_url": "https://paper.example.invalid/1",
                "source_type": "newspaper",
                "source_id": "paper-1",
            },
            {
                "article_id": 2,
                "title": "رئيس جامعة سوهاج يشهد توقيع اتفاقية مصرية نرويجية",
                "summary_generated": "شهد رئيس الجامعة توقيع اتفاقية تعاون مع شركة نرويجية للتدريب الطبي.",
                "published_at": "2026-12-07T11:00:00+00:00",
                "canonical_url": "https://paper.example.invalid/2",
                "source_type": "newspaper",
                "source_id": "paper-2",
            },
            {
                "article_id": 3,
                "title": "محافظ أسيوط: حملة موسعة لإزالة الإشغالات والتعديات",
                "summary_generated": "أكد محافظ أسيوط استمرار حملات إزالة الإشغالات والتعديات على الطرق العامة.",
                "published_at": "2026-12-07T12:00:00+00:00",
                "canonical_url": "https://paper.example.invalid/3",
                "source_type": "newspaper",
                "source_id": "paper-3",
            },
            {
                "article_id": 4,
                "title": "اخبار مصر اليوم الثلاثاء 2026/12/8",
                "published_at": "2026-12-07T20:00:00+00:00",
                "canonical_url": "https://www.youtube.com/watch?v=vid-overview",
                "source_type": "youtube",
                "source_id": "vid-overview",
                "transcript_provenance": "youtube_auto_caption",
                "_timed_chunks": [
                    (
                        "أعلنت الحكومة المصرية اليوم عن حزمة قرارات جديدة لدعم المواطنين",
                        0,
                        4000,
                    ),
                    (
                        "وقال رئيس الوزراء إن القرارات تشمل زيادة المعاشات",
                        4200,
                        8000,
                    ),
                    (
                        "شهدت محافظة أسيوط حملة لإزالة الإشغالات من الشوارع",
                        600000,
                        605000,
                    ),
                ],
            },
        ]

        result = _build_domain_overview_answer(
            rows,
            "politics",
            timeframe_days=7,
            window_label="خلال آخر 30 يوماً",
        )
        self.assertIsNotNone(result)
        answer = result["answer"]
        self.assertIn("خلال آخر 30 يوماً", answer)
        self.assertNotIn("آخر 7 أيام", answer)
        self.assertIn("القيادة والحكومة", answer)
        self.assertIn("<ul>", answer)
        self.assertTrue(answer.endswith("</ul>"))
        self.assertNotIn("أسيوط حملة", answer)
        self.assertNotIn("...", answer)
        self.assertTrue(_has_valid_citation(answer, len(result["sources"])))
        self.assertEqual(
            sorted(result["cited_indices"]),
            list(range(1, len(result["sources"]) + 1)),
        )
        video_sources = [
            source
            for source in result["sources"]
            if source["source_type"] == "youtube"
        ]
        self.assertTrue(video_sources)
        self.assertLessEqual(video_sources[0]["evidence_start_ms"], 8000)

    def test_gold_answer_states_latest_supported_date_and_corroborates_video(self):
        rows = [
            {
                "article_id": 11,
                "title": "ارتفاع سعر الذهب اليوم الاثنين 7 ديسمبر 2026 في الصاغة.. عيار 21 بكام؟",
                "summary_generated": "شهد سعر الذهب ارتفاعاً ليسجل عيار 21 نحو 5930 جنيهاً للجرام.",
                "chunks": ["سجل عيار 21 نحو 5930 جنيهاً للجرام."],
                "published_at": "2026-12-07T13:31:00+00:00",
                "canonical_url": "https://paper.example.invalid/gold",
                "source_name": "صحيفة تجريبية",
                "source_type": "newspaper",
                "source_id": "paper-gold",
            },
            {
                "article_id": 12,
                "title": "أسعار الذهب اليوم فى مصر عيار 21",
                "published_at": "2026-12-06T20:31:00+00:00",
                "canonical_url": "https://www.youtube.com/watch?v=vid-gold",
                "source_type": "youtube",
                "source_id": "vid-gold",
                "transcript_provenance": "youtube_auto_caption",
                "score": 0.9,
                "_timed_chunks": [
                    (
                        "اليوم الاثنين 7 ديسمبر 2026 سعر الذهب عيار 21 عند 5910 جنيه للبيع",
                        113800,
                        121592,
                    )
                ],
            },
        ]
        result = _build_gold_price_answer(
            rows,
            now=datetime(2026, 12, 8, 12, 0, tzinfo=CAIRO_TZ),
        )
        self.assertIsNotNone(result)
        answer = result["answer"]
        self.assertIn("لا يتوفر", answer)
        self.assertIn("7 ديسمبر 2026", answer)
        self.assertIn("5,930", answer)
        self.assertIn("5,910", answer)
        self.assertIn("[2]", answer)
        self.assertTrue(_has_valid_citation(answer, len(result["sources"])))
        self.assertEqual(result["sources"][0]["source_type"], "newspaper")
        self.assertEqual(result["sources"][1]["source_type"], "youtube")


class ConsentAndResponseCleanlinessTests(unittest.TestCase):
    
    def test_sufficient_latest_news_evidence_skips_discovery(self):
        question = "آخر أخبار مشروع النهر"
        row = matching_row()

        # Confirm that this fixture really represents sufficient evidence.
        assessment = assess_evidence(question, [row])
        self.assertTrue(assessment.sufficient)

        routed = RoutedQuery(
            intent="latest_news",
            original_query=question,
        )

        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", return_value=[row]), \
             patch(
                 "src.youtube_on_demand_discovery.discover_and_acquire",
                 side_effect=AssertionError(
                     "YouTube discovery must not run when initial evidence is sufficient"
                 ),
             ) as discover_mock, \
             patch(
                 "src.youtube_consent.create_approval",
                 side_effect=AssertionError(
                     "Approval must not be requested when initial evidence is sufficient"
                 ),
             ) as approval_mock, \
             patch(
                 "src.rag_engine.get_rag_llm_config",
                 return_value={
                     "model": "mock",
                     "base_url": "https://mock.invalid",
                     "api_key": "t",
                     "timeout": "1",
                 },
             ), \
             _llm_patch("بدأ مشروع النهر التشغيل التجريبي [1]."):
            result = _execute_answer_question_with_rag_unchecked(
                question,
                top_k=5,
                discovery_config=OnDemandDiscoveryConfig(enabled=True),
                newspaper_discovery=False,
            )

        discover_mock.assert_not_called()
        approval_mock.assert_not_called()
        self.assertFalse(result.get("approval_required", False))
    
    def test_insufficient_evidence_creates_approval_without_running_discovery(self):
        approval = {
            "token": "approval-token-1234567890",
            "id": 12,
            "status": "pending",
            "expires_at": "2026-12-07T23:59:59+00:00",
            "approval_required": True,
        }
        routed = RoutedQuery(intent="news_search", original_query=QUESTION)
        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", return_value=[]), \
             patch("src.youtube_consent.create_approval", return_value=approval), \
             patch(
                 "src.youtube_on_demand_discovery.discover_and_acquire",
                 side_effect=AssertionError("discovery must wait for consent"),
             ):
            result = _execute_answer_question_with_rag_unchecked(
                QUESTION,
                top_k=5,
                discovery_config=OnDemandDiscoveryConfig(enabled=True),
                newspaper_discovery=False,
            )

        self.assertTrue(result["approval_required"])
        self.assertIn("هل تسمح", result["answer"])
        self.assertNotIn("بيانات وصفية", result["answer"])
        self.assertNotIn("لم يُجرَ بحث يوتيوب", result["answer"])
        self.assertNotIn("البحث التلقائي", result["answer"])
        self.assertEqual(result["discovery"]["reason"], "approval_required")

    def test_response_cache_accepts_datetime_metadata(self):
        cache = RAGResponseCache(maxsize=2, ttl_seconds=60)
        cache.set(
            "سؤال اختبار الكاش",
            {"published_at": datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)},
        )
        cached = cache.get("سؤال اختبار الكاش")
        self.assertIsNotNone(cached)
        self.assertIsInstance(cached["published_at"], str)
        self.assertIn("2026-12-07", cached["published_at"])

    def test_insufficient_result_keeps_suggestions_structured_only(self):
        assessment = assess_evidence("مشروع النهر", [])
        discovery = {
            "used": False,
            "enabled": True,
            "suggestions": [
                {"video_id": "abc", "title": "مقترح", "metadata_only": True, "reason": "metadata_only"},
                {"video_id": "def", "title": "فيديو مفهرس", "metadata_only": False, "rag_available": True},
            ],
            "approval": {"token": "approval-token-1234567890"},
            "discovery_sources": ["newspaper", "youtube"],
        }
        result = _insufficient_evidence_result(
            question="مشروع النهر",
            assessment=assessment,
            discovery=discovery,
            target_date=None,
            governorate=None,
            category=None,
        )
        # Metadata-only candidates are internal diagnostics and must not be
        # surfaced as conversational answer content; evidence-backed ones may.
        self.assertEqual(result["suggested_videos"], [discovery["suggestions"][1]])
        self.assertNotIn("بيانات وصفية", result["answer"])
        self.assertNotIn("مقترح", result["answer"])
        self.assertIn("المصادر الصحفية ويوتيوب", result["answer"])

    def test_insufficient_result_drops_metadata_only_suggestions_from_conversational_payload(self):
        assessment = assess_evidence("مشروع النهر", [])
        discovery = {
            "used": False,
            "enabled": True,
            "suggestions": [
                {"video_id": "abc", "title": "مقترح", "metadata_only": True, "reason": "metadata_only"},
            ],
            "approval": {"token": "approval-token-1234567890"},
            "discovery_sources": ["newspaper", "youtube"],
        }
        result = _insufficient_evidence_result(
            question="مشروع النهر",
            assessment=assessment,
            discovery=discovery,
            target_date=None,
            governorate=None,
            category=None,
        )
        self.assertEqual(result["suggested_videos"], [])
        self.assertNotIn("بيانات وصفية", result["answer"])
        self.assertIn("هل تسمح", result["answer"])


class NewspaperDiscoveryTests(unittest.TestCase):
    def _terms(self):
        return assess_evidence("مواعيد المونوريل", []).terms

    def test_discovery_requires_enabled_specific_news_question(self):
        terms = self._terms()
        allowed, reason = should_attempt_newspaper_discovery(
            config=NewspaperDiscoveryConfig(enabled=True),
            source_types=None,
            intent="news_search",
            terms=terms,
        )
        self.assertTrue(allowed)
        self.assertEqual(reason, "insufficient_evidence")

        self.assertFalse(
            should_attempt_newspaper_discovery(
                config=NewspaperDiscoveryConfig(enabled=False),
                source_types=None,
                intent="news_search",
                terms=terms,
            )[0]
        )
        self.assertFalse(
            should_attempt_newspaper_discovery(
                config=NewspaperDiscoveryConfig(enabled=True),
                source_types=("youtube",),
                intent="news_search",
                terms=terms,
            )[0]
        )
        self.assertFalse(
            should_attempt_newspaper_discovery(
                config=NewspaperDiscoveryConfig(enabled=True),
                source_types=None,
                intent="count_stats",
                terms=terms,
            )[0]
        )

    def test_bing_redirect_is_unwrapped_and_candidate_is_filtered_by_subject(self):
        wrapped = (
            "https://www.bing.com/news/apiclick.aspx?ref=FexRss&aid=&url="
            "https%3a%2f%2fwww.elbalad.news%2f7207503&c=1"
        )
        self.assertEqual(_publisher_url(wrapped), "https://www.elbalad.news/7207503")
        self.assertTrue(_candidate_is_relevant("مواعيد المونوريل الجديدة", "", self._terms()))
        self.assertFalse(_candidate_is_relevant("نتائج مباريات الدوري", "", self._terms()))

    def test_acquires_and_indexes_after_approval(self):
        candidate = {
            "url": "https://www.elbalad.news/7207503",
            "canonical_url": "https://www.elbalad.news/7207503",
            "title": "مواعيد المونوريل الجديدة",
            "summary": "تشغيل المونوريل حتى 11 مساءً",
            "published_at": "Sun, 06 Dec 2026 09:30:00 GMT",
            "feed_url": "https://www.bing.com/news/search?q=monorail",
            "query": "مواعيد المونوريل",
        }
        details = {
            "title": "مواعيد المونوريل الجديدة",
            "summary": "تشغيل المونوريل حتى 11 مساءً",
            "article_text": "أعلنت الهيئة مواعيد تشغيل المونوريل الجديدة حتى الحادية عشرة مساءً. " * 5,
            "published_at": "2026-12-06T09:30:00+00:00",
            "category": "محليات",
            "image_url": "",
        }
        with patch(
            "src.newspaper_on_demand_discovery._existing_matching_articles",
            return_value=[],
        ), patch(
            "src.newspaper_on_demand_discovery._search_candidates",
            return_value=([candidate], []),
        ), patch(
            "src.newspaper_on_demand_discovery._existing_urls",
            return_value=set(),
        ), patch(
            "src.newspaper_on_demand_discovery.extract_full_article_details",
            return_value=details,
        ), patch(
            "src.newspaper_on_demand_discovery._persist_and_index",
            return_value={"analyzed": 1, "loaded": 1, "embedded": 4, "chunks": 2},
        ):
            result = discover_and_acquire_newspapers(
                "مواعيد المونوريل",
                terms=self._terms(),
                config=NewspaperDiscoveryConfig(enabled=True),
                db_config={},
                trace_id="test",
            )

        self.assertTrue(result["used"])
        self.assertEqual(result["reason"], "acquired_and_indexed")
        self.assertEqual(len(result["acquired"]), 1)
        self.assertTrue(result["acquired"][0]["rag_available"])

    def test_already_indexed_candidate_is_reused_not_refetched(self):
        candidate = {
            "url": "https://www.elbalad.news/7207503",
            "canonical_url": "https://www.elbalad.news/7207503",
            "title": "مواعيد المونوريل الجديدة",
            "summary": "",
            "published_at": "",
            "feed_url": "",
            "query": "مواعيد المونوريل",
        }
        with patch(
            "src.newspaper_on_demand_discovery._existing_matching_articles",
            return_value=[],
        ), patch(
            "src.newspaper_on_demand_discovery._search_candidates",
            return_value=([candidate], []),
        ), patch(
            "src.newspaper_on_demand_discovery._existing_urls",
            return_value={candidate["canonical_url"]},
        ), patch(
            "src.newspaper_on_demand_discovery.extract_full_article_details",
            side_effect=AssertionError("must not refetch an indexed article"),
        ):
            result = discover_and_acquire_newspapers(
                "مواعيد المونوريل",
                terms=self._terms(),
                config=NewspaperDiscoveryConfig(enabled=True),
                db_config={},
                trace_id="test",
            )

        self.assertTrue(result["used"])
        self.assertEqual(result["reason"], "all_candidates_already_indexed")
        self.assertEqual(result["acquired"], [])
        self.assertEqual(result["reused"][0]["url"], candidate["url"])

    def test_approved_newspaper_discovery_feeds_second_retrieval(self):
        acquisition = {
            "used": True,
            "enabled": True,
            "queries": ["مشروع النهر"],
            "candidates": 1,
            "selected": [{"url": matching_row()["canonical_url"], "title": matching_row()["title"]}],
            "acquired": [
                {
                    "url": matching_row()["canonical_url"],
                    "title": matching_row()["title"],
                    "status": "indexed",
                    "rag_available": True,
                }
            ],
            "reused": [],
            "skipped": [],
            "errors": [],
            "evidence_after_discovery": True,
            "reason": "acquired_and_indexed",
        }
        calls: list[int | None] = []
        acquisition_state = {"done": False}

        def fake_retrieve(**kwargs):
            calls.append(kwargs.get("days"))
            return [matching_row()] if acquisition_state["done"] else []

        def fake_acquisition(*args, **kwargs):
            acquisition_state["done"] = True
            return acquisition

        routed = RoutedQuery(intent="news_search", original_query=QUESTION)
        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
             patch(
                 "src.newspaper_on_demand_discovery.NewspaperDiscoveryConfig.from_env",
                 return_value=NewspaperDiscoveryConfig(enabled=True),
             ), \
             patch(
                 "src.newspaper_on_demand_discovery.discover_and_acquire_newspapers",
                 side_effect=fake_acquisition,
             ), \
             patch(
                 "src.rag_engine.get_rag_llm_config",
                 return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "t", "timeout": "1"},
             ), \
             _llm_patch("أعلنت الحكومة بدء تشغيل مشروع النهر [1]."):
            result = _execute_answer_question_with_rag_unchecked(
                QUESTION,
                top_k=5,
                discovery_config=OnDemandDiscoveryConfig(enabled=False),
                discovery_approved=True,
                newspaper_discovery=True,
            )

        self.assertTrue(result["discovery"]["newspaper"]["used"])
        self.assertTrue(result["discovery"]["evidence_after_discovery"])
        self.assertEqual(result["sources"][0]["canonical_url"], matching_row()["canonical_url"])


if __name__ == "__main__":
    unittest.main()
