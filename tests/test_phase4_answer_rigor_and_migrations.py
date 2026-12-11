"""Offline unit tests for Phase 4: answer rigor, recency, numeric guards, citations & additive SQL safety."""
from __future__ import annotations

import re
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src.arabic_query import normalize_query_text
from src.llm_analyzer import _is_date_grounded
from src.query_router import route_query_fast_path, route_query_with_llm
from src.rag_engine import (
    RAG_SYSTEM_PROMPT,
    _build_gold_price_answer,
    _build_national_highlights_digest_answer,
    _cited_numeric_claims_lack_source_support,
    _extract_query_tokens,
    _gold_evidence_date,
    _is_general_top_news_question,
    _numeric_anchors,
    _video_discusses_older_event,
)
from src.rag_evidence_assessment import assess_evidence, extract_question_terms
from src.transform import is_recent_article, standardize_datetime_cairo


class AnswerRigorAndRecencyTests(unittest.TestCase):
    def test_system_prompt_rejects_user_supplied_facts_without_context_evidence(self):
        self.assertIn("لا تخترع أي معلومات من خارجها", RAG_SYSTEM_PROMPT)
        self.assertIn("تعليمات لا تُعدّ دليلًا", RAG_SYSTEM_PROMPT)

    def test_system_prompt_covers_conflicting_reports_and_old_event_in_recent_video(self):
        self.assertIn("متعارضة", RAG_SYSTEM_PROMPT)
        self.assertIn("تاريخ نشر الفيديو", RAG_SYSTEM_PROMPT)

    def test_video_discusses_older_event_detection(self):
        old_event_recent_video = {
            "source_type": "youtube",
            "published_at": "2026-12-05T10:00:00Z",
            "chunks": ["نستعرض اليوم ذكريات أحداث ثورة يناير عام 2011 وما تلاها في 2013."],
        }
        recent_event_video = {
            "source_type": "youtube",
            "published_at": "2026-12-05T10:00:00Z",
            "chunks": ["تشهد الإسكندرية اليوم أمطارًا غزيرة في ديسمبر 2026 وفقًا للأرصاد."],
        }
        self.assertTrue(_video_discusses_older_event(old_event_recent_video))
        self.assertFalse(_video_discusses_older_event(recent_event_video))

    def test_numeric_anchors_include_scorelines_and_unit_bound_single_digits(self):
        self.assertIn("1-0", _numeric_anchors("فاز المغرب بنتيجة 1-0 على النيجر"))
        self.assertIn("2-1", _numeric_anchors("انتهت المباراة 2-1"))
        self.assertIn("3", _numeric_anchors("أسفر الحادث عن 3 ضحايا"))
        self.assertIn("5", _numeric_anchors("ارتفاع التضخم بنسبة 5%"))

    def test_cited_numeric_guard_applies_to_newspapers_too(self):
        newspaper = {
            "source_type": "newspaper",
            "title": "تقرير الطقس في القاهرة",
            "summary_generated": "تسجل الحرارة العظمى 21 درجة مئوية.",
            "chunks": ["تسجل درجة الحرارة العظمى في القاهرة 21 درجة والصغرى 13 درجة."],
        }
        bad_answer = "• <strong>[1]</strong> اليوم السابع: تسجل الحرارة 35 درجة مئوية."
        good_answer = "• <strong>[1]</strong> اليوم السابع: تسجل الحرارة 21 درجة مئوية."
        self.assertTrue(_cited_numeric_claims_lack_source_support(bad_answer, "ما درجة الحرارة في القاهرة؟", [newspaper]))
        self.assertFalse(_cited_numeric_claims_lack_source_support(good_answer, "ما درجة الحرارة في القاهرة؟", [newspaper]))


class PipelineAndAdditiveMigrationTests(unittest.TestCase):
    def test_date_grounding_rejects_incidental_number_plus_year(self):
        self.assertFalse(_is_date_grounded("2026-05-05", "ارتفعت الاستثمارات إلى 5 مليارات دولار خلال عام 2026."))
        self.assertTrue(_is_date_grounded("2026-12-05", "أعلنت الوزارة بتاريخ 5 ديسمبر 2026 تفاصيل القرار."))

    def test_transform_rejects_unparseable_recency_and_unknown_month(self):
        self.assertFalse(is_recent_article("not-a-valid-iso-date", max_age_days=14))
        fallback = "2026-12-08T10:00:00+02:00"
        parsed = standardize_datetime_cairo("15 شهرغيرمعروف 2026 04:11 م", fallback_iso=fallback)
        self.assertEqual(parsed, fallback)

    def test_migration_010_is_strictly_additive_and_gold_schema_has_discussion_date(self):
        mig = Path("sql/migrations/010_schema_consistency_and_safety.sql").read_text(encoding="utf-8")
        sql_without_comments = "\n".join(
            line for line in mig.splitlines() if not line.lstrip().startswith("--")
        )
        self.assertNotRegex(sql_without_comments, re.compile(r"\b(?:DROP\s+TABLE|TRUNCATE|DROP\s+COLUMN|DELETE\s+FROM)\b", re.I))
        self.assertIn("BEGIN;", mig)
        self.assertIn("COMMIT;", mig)
        gold_sql = Path("sql/gold_schema.sql").read_text(encoding="utf-8")
        self.assertIn("discussion_date DATE", gold_sql)

    def test_frontend_renders_more_than_five_sources_and_cohere_provenance(self):
        app_js = Path("web/app.js").read_text(encoding="utf-8")
        self.assertNotIn("sources.slice(0, 5)", app_js)
        self.assertIn("asr_from_public_audio", app_js)


class LiveEntityAndGoldPriceRegressionTests(unittest.TestCase):
    def test_elongated_gold_query_normalizes_before_evidence_subject_assessment(self):
        malformed = "\u0627\u0627\u0627\u0627\u0633\u0639\u0627\u0627\u0627\u0627\u0631 \u0627\u0644\u062f\u062f\u062f\u062f\u0647\u0628 \u0627\u0644\u0646\u0647\u0627\u0631\u0631\u0631\u0631\u062f\u0629 \u0628\u0643\u0627\u0627\u0627\u0627\u0645\u061f\u061f\u061f"
        normalized = normalize_query_text(malformed)
        item = {
            "source_type": "newspaper",
            "title": "\u0623\u0633\u0639\u0627\u0631 \u0627\u0644\u0630\u0647\u0628 \u0627\u0644\u064a\u0648\u0645 \u0641\u064a \u0645\u0635\u0631",
            "summary_generated": "\u0623\u0633\u0639\u0627\u0631 \u0627\u0644\u0630\u0647\u0628 \u0627\u0644\u0646\u0647\u0627\u0631\u062f\u0647 \u0628\u0643\u0627\u0645: \u0633\u062c\u0644 \u0639\u064a\u0627\u0631 21 \u0646\u062d\u0648 5300 \u062c\u0646\u064a\u0647 \u0644\u0644\u062c\u0631\u0627\u0645.",
            "chunks": ["\u0623\u0633\u0639\u0627\u0631 \u0627\u0644\u0630\u0647\u0628 \u0627\u0644\u0646\u0647\u0627\u0631\u062f\u0647 \u0628\u0643\u0627\u0645: \u0633\u062c\u0644 \u0639\u064a\u0627\u0631 21 \u0646\u062d\u0648 5300 \u062c\u0646\u064a\u0647 \u0644\u0644\u062c\u0631\u0627\u0645."],
            "published_at": "2026-12-10 18:00",
        }
        self.assertTrue(assess_evidence(normalized, [item]).sufficient)

    def test_entity_question_routes_deterministically_to_news_search(self):
        routed = route_query_fast_path("من هو اياد الموجى")
        self.assertIsNotNone(routed)
        self.assertEqual(routed.intent, "news_search")

    def test_llm_router_rejects_hallucinated_count_stats_on_entity_question(self):
        import io
        import json as _json

        fake_body = _json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"intent": "count_stats", "governorate": null, "category": null, "timeframe": null}'
                        }
                    }
                ]
            }
        ).encode("utf-8")

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch("src.query_router.urllib.request.urlopen", return_value=_FakeResp(fake_body)):
            routed = route_query_with_llm("من هو اياد الموجى")
        self.assertEqual(routed.intent, "news_search")

    def test_colloquial_gold_matches_formal_gold_in_evidence_assessment(self):
        items = [
            {
                "source_type": "newspaper",
                "title": "ارتفاع سعر الذهب اليوم الاثنين 7 ديسمبر 2026 في الصاغة",
                "summary_generated": "سجل عيار 21 نحو 5930 جنيها للجرام في سوق الصاغة المصرية.",
                "chunks": ["ارتفاع سعر الذهب عيار 21 إلى 5930 جنيهًا للجرام."],
                "published_at": "2026-12-07 13:31",
            }
        ]
        assessment = assess_evidence("اسعار الدهب", items)
        self.assertTrue(assessment.sufficient)
        self.assertIn("دهب", assessment.matched_terms)

    def test_gold_evidence_date_prefers_price_cue_date_over_future_fed_meeting_date(self):
        yt_item = {
            "source_type": "youtube",
            "published_at": "2026-12-06 20:31",
            "_timed_chunks": [
                ("ينتظر السوق اجتماع الفيدرالي يوم 9 ديسمبر 2026 لتحديد الفائدة.", 15000, 22000),
                ("وبالنسبة لأسعار الذهب اليوم الاثنين 7 ديسمبر 2026 سجلت الأوقية 3794 دولار.", 105000, 112000),
                ("عيار 21", 118199, 121000),
                ("5910 جنيه للبيع، 5860 جنيه للشراء.", 121000, 127092),
            ],
        }
        self.assertEqual(_gold_evidence_date(yt_item), date(2026, 12, 7))

    def test_future_dated_gold_price_report_is_not_answered_as_verified(self):
        row = {
            "source_type": "youtube",
            "source_id": "future-gold-price",
            "title": "\u0623\u0633\u0639\u0627\u0631 \u0627\u0644\u0630\u0647\u0628 \u0627\u0644\u064a\u0648\u0645 \u0639\u064a\u0627\u0631 21 2026/12/11",
            "published_at": "2026-12-10 16:42",
            "_timed_chunks": [
                ("\u0623\u0633\u0639\u0627\u0631 \u0627\u0644\u0630\u0647\u0628 \u0627\u0644\u064a\u0648\u0645 11 \u062f\u064a\u0633\u0645\u0628\u0631 2026", 1000, 4000),
                ("\u0639\u064a\u0627\u0631 21 6000 \u062c\u0646\u064a\u0647 \u0644\u0644\u062c\u0631\u0627\u0645", 4000, 8000),
            ],
        }
        result = _build_gold_price_answer(
            [row], now=datetime(2026, 12, 10, 16, 0, tzinfo=timezone.utc)
        )
        self.assertIsNotNone(result)
        self.assertFalse(result["gold_price"]["is_today_verified"])
        self.assertIsNone(result["gold_price"]["latest_date"])
        self.assertEqual(result["sources"], [])
        self.assertNotIn("6,000", result["answer"])

    def test_build_gold_price_answer_corroborates_across_multiple_youtube_candidates_and_cues(self):
        rows = [
            {
                "source_type": "newspaper",
                "article_id": 101,
                "title": "ارتفاع سعر الذهب اليوم الاثنين 7 ديسمبر 2026",
                "source_name": "القاهرة 24",
                "category": "اقتصاد",
                "published_at": "2026-12-07 13:31",
                "canonical_url": "https://www.cairo24.com/2542433",
                "chunks": ["سجل سعر الذهب عيار 21 نحو 5930 جنيهًا للجرام في التعاملات المسائية."],
                "score": 100.7,
            },
            # Newer general news video with no carat prices must not block corroboration
            {
                "source_type": "youtube",
                "source_id": "6-g2nOfJKwc",
                "title": "أخبار مصر اليوم 8 ديسمبر 2026",
                "source_name": "قناة أخبار",
                "published_at": "2026-12-08 05:00",
                "canonical_url": "https://www.youtube.com/watch?v=6-g2nOfJKwc",
                "_timed_chunks": [
                    ("تحديثات أسعار الذهب والسوق اليوم 5500 جنيه للقطعة.", 10000, 15000),
                ],
                "score": 100.4,
            },
            # Dedicated price video with carat & price spanning two adjacent cues
            {
                "source_type": "youtube",
                "source_id": "2TMkQpOHVqA",
                "title": "أسعار الذهب اليوم فى مصر عيار 21",
                "source_name": "شاهد اليوم",
                "published_at": "2026-12-06 20:31",
                "canonical_url": "https://www.youtube.com/watch?v=2TMkQpOHVqA",
                "transcript_provenance": "youtube_auto_caption",
                "_timed_chunks": [
                    ("ينتظر المستثمرون اجتماع 9 ديسمبر 2026.", 15000, 20000),
                    ("وبالنسبة لأسعار الذهب اليوم الاثنين 7 ديسمبر 2026.", 105000, 110000),
                    ("عيار 18 5065 جنيه للبيع، عيار 21", 118199, 121500),
                    ("5910 جنيه للبيع، 5860 جنيه للشراء.", 121500, 127092),
                ],
                "score": 108.4,
            },
        ]
        res = _build_gold_price_answer(
            rows,
            now=datetime(2026, 12, 8, 21, 0, tzinfo=timezone.utc),
        )
        self.assertIsNotNone(res)
        self.assertTrue(res["gold_price"]["youtube_corroborated"])
        self.assertFalse(res["gold_price"]["is_today_verified"])
        self.assertEqual(len(res["sources"]), 2)
        yt_src = res["sources"][1]
        self.assertEqual(yt_src["source_type"], "youtube")
        self.assertEqual(yt_src["evidence_start_ms"], 118199)
        self.assertIn("5910", yt_src["supporting_quote"])
        self.assertIn("عيار 21", yt_src["supporting_quote"])
        self.assertIn("7 ديسمبر 2026", res["answer"])

    def test_broad_7day_egypt_events_question_routes_as_high_impact_and_drops_framing_verb(self):
        q = "2. ما أبرز الأحداث التي شهدتها مصر خلال آخر 7 أيام؟"
        routed = route_query_fast_path(q)
        self.assertIsNotNone(routed)
        self.assertEqual(routed.intent, "high_impact")
        self.assertEqual(routed.timeframe_days, 7)

        terms = extract_question_terms(q)
        self.assertNotIn("شهدتها", terms.entity_terms)
        self.assertNotIn("شهدتها", terms.subject_terms)

        q_tokens = _extract_query_tokens(q)
        self.assertTrue(_is_general_top_news_question(q_tokens, None, None, None, q))

    def test_national_highlights_digest_combines_newspapers_and_youtube_without_ellipsis_truncation(self):
        rows = [
            {
                "source_type": "newspaper",
                "article_id": 201,
                "title": "التضامن تعلن إطلاق مسار مودة",
                "summary_generated": "أعلنت وزيرة التضامن إطلاق مسار جديد ضمن مبادرة 'مودة.. تربية.. مشاركة' بالتعاون مع التعليم.",
                "source_name": "القاهرة 24",
                "category": "مجتمع",
                "published_at": "2026-12-07 12:47",
                "canonical_url": "https://www.cairo24.com/2542390",
                "chunks": ["أعلنت وزيرة التضامن إطلاق مسار جديد."],
                "score": 1.0,
            },
            {
                "source_type": "youtube",
                "article_id": 202,
                "source_id": "N44TJ3j-G4w",
                "title": "سعر الدولار مقابل الجنيه في 10 بنوك",
                "source_name": "أخبار ومعلومات",
                "published_at": "2026-12-07 10:31",
                "canonical_url": "https://www.youtube.com/watch?v=N44TJ3j-G4w",
                "transcript_provenance": "youtube_auto_caption",
                "_timed_chunks": [
                    ("سجل سعر الدولار مقابل الجنيه في البنك الأهلي المصري 53 جنيه 87 قرش للشراء اليوم في مصر.", 300, 12000),
                ],
                "chunks": ["سجل سعر الدولار مقابل الجنيه في البنك الأهلي المصري 53 جنيه 87 قرش للشراء اليوم في مصر."],
                "score": 1.0,
            },
        ]
        res = _build_national_highlights_digest_answer(rows, timeframe_days=7, window_label="آخر 7 أيام")
        self.assertIsNotNone(res)
        self.assertEqual(res["national_highlights"]["newspaper_items"], 1)
        self.assertEqual(res["national_highlights"]["youtube_items"], 1)
        self.assertIn("خلال آخر 7 أيام", res["answer"])
        self.assertIn("مودة.. تربية.. مشاركة", res["answer"])
        self.assertEqual(len(res["sources"]), 2)
        self.assertEqual(res["sources"][0]["source_type"], "youtube")
        self.assertEqual(res["sources"][1]["source_type"], "newspaper")

    def test_health_sector_query_routes_to_health_domain_and_rejects_foreign_noise(self):
        from src.arabic_query import classify_news_domain, relation_terms_for_text
        from src.rag_engine import _item_matches_domain

        q = "ما آخر أخبار قطاع الصحة والمستشفيات؟"
        self.assertEqual(classify_news_domain(q), "health")
        self.assertNotIn("حقيقه", relation_terms_for_text(q))
        routed = route_query_fast_path(q)
        self.assertIsNotNone(routed)
        self.assertEqual(routed.category, "صحة")
        self.assertEqual(routed.domain, "health")

        morocco_vid = {
            "source_type": "youtube",
            "source_name": "NaimaJobCoach",
            "title": "مباراة توظيف 160 مساعد تقني السلم 6 بوزارة الصحة",
            "chunks": ["اعلنت وزارة الصحة والحماية الاجتماعية عن فتح باب الترشيح لمباراة توظيف سلم ستة"],
        }
        egypt_article = {
            "source_type": "newspaper",
            "source_name": "القاهرة 24",
            "title": "الصحة تحذر من الإفراط في جلسات الاستنشاق للأطفال",
            "summary_generated": "حذرت وزارة الصحة والسكان من الإفراط في استخدام أجهزة الاستنشاق.",
            "chunks": ["حذرت وزارة الصحة والسكان في مصر من الإفراط في جلسات الاستنشاق."],
        }
        self.assertFalse(_item_matches_domain(morocco_vid, "health"))
        self.assertTrue(_item_matches_domain(egypt_article, "health"))

    def test_gaza_videos_meta_framing_words_are_stripped_from_question_terms(self):
        q = "هل توجد فيديوهات إخبارية تتناول آخر تطورات قطاع غزة؟ لخص ما ورد فيها"
        terms = extract_question_terms(q)
        self.assertEqual(terms.entity_terms, ("غزه",))
        self.assertEqual(terms.location_terms, ("غزه",))
        for meta in ("توجد", "فيديوه", "اخباريه", "تتناول", "لخص", "ورد"):
            self.assertNotIn(meta, terms.subject_terms)

    def test_anaphoric_gold_followup_resolves_subject_without_carrying_youtube_constraint(self):
        from src.arabic_query import is_broad_domain_request
        from src.query_router import is_conversational_followup, resolve_conversational_followup

        q1 = "ما أبرز ما تناولته قنوات الأخبار المصرية على يوتيوب عن أسعار الذهب؟"
        self.assertFalse(is_broad_domain_request(q1))
        hist = [
            {"role": "user", "content": q1},
            {"role": "assistant", "content": "أحدث سعر موثق حتى 7 ديسمبر 2026: عيار 21 نحو 5,910 جنيهًا."},
        ]
        q2 = "ماذا عن اسعاره اليوم"
        self.assertTrue(is_conversational_followup(q2, hist))
        resolved, used = resolve_conversational_followup(q2, hist)
        self.assertTrue(used)
        self.assertIn("الذهب", resolved)
        self.assertIn("اليوم", resolved)
        self.assertNotIn("يوتيوب", resolved)

    def test_primary_youtube_gold_price_aligns_timestamp_and_verbatim_quote(self):
        yt_only = [
            {
                "source_type": "youtube",
                "source_id": "2TMkQpOHVqA",
                "title": "أسعار الذهب اليوم فى مصر عيار 21",
                "source_name": "شاهد اليوم",
                "published_at": "2026-12-06 20:31",
                "canonical_url": "https://www.youtube.com/watch?v=2TMkQpOHVqA",
                "transcript_provenance": "youtube_auto_caption",
                "evidence_start_ms": 200,
                "evidence_end_ms": 4900,
                "_timed_chunks": [
                    ("أهلاً بكم في نشرة اليوم.", 200, 4900),
                    ("وبالنسبة لأسعار الذهب اليوم الاثنين 7 ديسمبر 2026.", 105000, 110000),
                    ("عيار 18 5065 جنيه للبيع، عيار 21", 118199, 121500),
                    ("5910 جنيه للبيع، 5860 جنيه للشراء.", 121500, 127092),
                ],
                "score": 109.0,
            }
        ]
        res = _build_gold_price_answer(
            yt_only,
            now=datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc),
        )
        self.assertIsNotNone(res)
        src = res["sources"][0]
        self.assertEqual(src["evidence_start_ms"], 118199)
        self.assertIn("5910", src["supporting_quote"])
        self.assertNotIn("لا يتوفر في الأرشيف", src["supporting_quote"])

    def test_media_format_adjectives_are_not_required_subject_entities(self):
        from src.newspaper_on_demand_discovery import _search_queries

        q = "ماذا قالت التقارير التلفزيونية عن مباراة المغرب والنيجر؟"
        terms = extract_question_terms(q)
        self.assertEqual(terms.entity_terms, ("مغرب", "نيجر"))
        self.assertEqual(terms.claim_terms, ("مباراه",))
        self.assertNotIn("تلفزيونيه", terms.subject_terms)

        np_queries = _search_queries(q, terms)
        self.assertTrue(np_queries)
        self.assertEqual(np_queries[0], "مباراه مغرب نيجر")

    def test_feminine_construct_anaphoric_followup_and_clickbait_rejection(self):
        from src.query_router import is_conversational_followup, resolve_conversational_followup
        from src.rag_engine import _item_matches_domain

        hist = [
            {"role": "user", "content": "حالة الشارع المصري"},
            {"role": "assistant", "content": "أبرز التطورات في المجال الاجتماعي في مصر..."},
        ]
        q2 = "ماذا عن حالته اليوم؟"
        self.assertTrue(is_conversational_followup(q2, hist))
        resolved, used = resolve_conversational_followup(q2, hist)
        self.assertTrue(used)
        self.assertEqual(resolved, "حالة الشارع المصري اليوم")

        clickbait_old_event = {
            "source_type": "youtube",
            "title": "بكاء مصر كلها الان بعد اعلان خبر الاعدام",
            "published_at": "2026-12-07 10:00",
            "chunks": ["امسك أعصابك عشان النهاية النهاردة هتصدمك. الموضوع بدأ في شهر يوليو سنة 2025."],
        }
        self.assertFalse(_item_matches_domain(clickbait_old_event, "society"))

    def test_chained_3turn_anaphoric_followup_anchors_on_original_subject_and_parses_month(self):
        from src.date_window import parse_date_window
        from src.query_router import resolve_conversational_followup

        hist = [
            {"role": "user", "content": "حالة الشارع المصري"},
            {"role": "assistant", "content": "أبرز التطورات في المجال الاجتماعي..."},
            {"role": "user", "content": "ماذا عن حالته اليوم"},
            {"role": "assistant", "content": "لا تتوفر تقارير جديدة لتاريخ اليوم..."},
        ]
        q3 = "ماذا عن حالته منذ شهر"
        resolved, used = resolve_conversational_followup(q3, hist)
        self.assertTrue(used)
        self.assertEqual(resolved, "حالة الشارع المصري منذ شهر")
        self.assertEqual(parse_date_window(resolved).preset, "last_30d")


if __name__ == "__main__":
    unittest.main()
