"""Comprehensive generalized regression tests covering all 20 reliability criteria
plus unseen inputs across Egyptian governorates, categories, temporal windows,
YouTube transcript quality, Arabic NLP, consent workflows, and citation integrity.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.arabic_query import (
    arabic_morphological_variants,
    classify_news_domain,
    detect_and_convert_english_keyboard_arabic,
)
from src.date_window import parse_date_window
from src.query_router import resolve_conversational_followup, route_query
from src.rag_engine import (
    _answer_declares_no_relevant_coverage,
    _build_domain_overview_answer,
    _insufficient_evidence_result,
    _item_matches_domain,
    _merge_dual_source_results,
    _overview_youtube_claim,
    _video_discusses_older_event,
    _video_timestamp_url,
)
from src.rag_evidence_assessment import assess_evidence, extract_question_terms
from src.transcript_validation import transcript_excerpt_quality_issue


class GeneralizedReliabilityRegressionTests(unittest.TestCase):
    # 1. Broad social-news question & topic relevance
    def test_01_broad_social_domain_filters_noise_and_keeps_genuine_social_news(self):
        self.assertEqual(classify_news_domain("ما هي الأوضاع الاجتماعية في مصر؟"), "society")

        valid_welfare = {
            "source_type": "newspaper",
            "article_id": 101,
            "title": "التضامن: فرق التدخل السريع تعاملت مع 9 بلاغات لحالات بلا مأوى",
            "summary_generated": "تعاملت فرق التدخل السريع بوزارة التضامن الاجتماعي مع 9 بلاغات لحالات بلا مأوى.",
            "chunks": ["تعاملت فرق التدخل السريع بوزارة التضامن الاجتماعي مع 9 بلاغات لحالات بلا مأوى."],
            "published_at": "2026-12-06T10:00:00+02:00",
        }
        social_media_trap = {
            "source_type": "newspaper",
            "article_id": 102,
            "title": "تداول فيديو عبر مواقع التواصل الاجتماعي لحفل فني",
            "summary_generated": "تداول رواد مواقع التواصل الاجتماعي مقطع فيديو لحفل غنائي.",
            "chunks": ["تداول رواد مواقع التواصل الاجتماعي مقطع فيديو لحفل غنائي."],
            "published_at": "2026-12-06T10:00:00+02:00",
        }
        recycling_factory = {
            "source_type": "newspaper",
            "article_id": 103,
            "title": "محافظ الفيوم يبحث إقامة مصنع لتدوير المخلفات الصلبة",
            "summary_generated": "استعرض محافظ الفيوم آليات إقامة مصنع لتدوير المخلفات بمنطقة كوم أوشيم.",
            "chunks": ["استعرض محافظ الفيوم آليات إقامة مصنع لتدوير المخلفات الصلبة."],
            "published_at": "2026-12-06T10:00:00+02:00",
        }
        water_outage = {
            "source_type": "newspaper",
            "article_id": 104,
            "title": "قطع المياه عن شبين الكوم لمدة 4 ساعات لأعمال الصيانة",
            "summary_generated": "أعلنت شركة مياه الشرب قطع المياه عن شبين الكوم لأعمال الصيانة.",
            "chunks": ["قطع المياه عن شبين الكوم لمدة 4 ساعات لأعمال الصيانة."],
            "published_at": "2026-12-06T10:00:00+02:00",
        }
        brokerage_video = {
            "source_type": "youtube",
            "source_id": "egx01",
            "title": "البورصة المصرية - برنامج صباح الخير يا بورصة",
            "chunks": ["تحليل أهم الأسهم ومؤشر EGX30 ارابيا انفستمنت."],
            "published_at": "2026-12-07T09:00:00+02:00",
        }

        self.assertTrue(_item_matches_domain(valid_welfare, "society"))
        self.assertFalse(_item_matches_domain(social_media_trap, "society"))
        self.assertFalse(_item_matches_domain(recycling_factory, "society"))
        self.assertFalse(_item_matches_domain(water_outage, "society"))
        self.assertFalse(_item_matches_domain(brokerage_video, "society"))

    # 2. Recent gold-news & unseen commodity/price questions
    def test_02_gold_and_unseen_price_morphology(self):
        self.assertIn("سعر", arabic_morphological_variants("أسعار"))
        self.assertIn("ذهب", arabic_morphological_variants("دهب"))
        gold_yt = {
            "source_type": "youtube",
            "source_id": "goldVid01",
            "title": "metadata ignored",
            "chunks": ["سجل سعر الذهب عيار 21 اليوم نحو 5910 جنيهات للجرام في سوق الصاغة."],
            "evidence_start_ms": 118000,
            "transcript_provenance": "youtube_auto_caption",
        }
        a_gold = assess_evidence("ما آخر أسعار الدهب؟", [gold_yt])
        self.assertTrue(a_gold.sufficient)
        # Unseen commodity question with plural/singular shift
        wheat_news = {
            "source_type": "newspaper",
            "article_id": 202,
            "title": "تحديد سعر القمح المحلي للموسم الجديد",
            "chunks": ["أعلنت وزارة التموين سعر القمح المحلي للموسم الزراعي الجديد."],
        }
        a_wheat = assess_evidence("ما هي أسعار القمح المحلي؟", [wheat_news])
        self.assertTrue(a_wheat.sufficient)

    # 3. Warraq accident/fire question + unseen disjunctive broken-plural queries
    def test_03_warraq_and_unseen_disjunctive_broken_plural_queries(self):
        q_warraq = "هل توجد أخبار عن حوادث أو حرائق في الوراق؟"
        terms = extract_question_terms(q_warraq)
        self.assertIn("وراق", terms.location_terms)
        self.assertTrue(any("حرائق" in g and "حوادث" in g for g in terms.disjunction_groups))

        warraq_video = {
            "source_type": "youtube",
            "source_id": "warraqVid1",
            "title": "عنوان وصفي فقط",
            "chunks": ["اندلع حريق كبير داخل مخزن بمنطقة الوراق بمحافظة الجيزة وتمكنت قوات الحماية المدنية من السيطرة عليه."],
            "evidence_start_ms": 15000,
            "transcript_provenance": "youtube_public_transcript_ui",
        }
        res_warraq = assess_evidence(q_warraq, [warraq_video])
        self.assertTrue(res_warraq.sufficient)
        self.assertEqual(len(res_warraq.usable_items), 1)

        # Unseen disjunction + broken plural: أمطار أو سيول in Aswan matched by singular سيل
        aswan_news = {
            "source_type": "newspaper",
            "article_id": 301,
            "title": "سيل مفاجئ يضرب طريقاً في أسوان",
            "chunks": ["شهدت محافظة أسوان سيل مفاجئ أدى إلى إغلاق طريق زراعي مؤقتاً."],
        }
        res_aswan = assess_evidence("هل توجد أمطار أو سيول في أسوان؟", [aswan_news])
        self.assertTrue(res_aswan.sufficient)

    # 4. Same incident in Warraq vs Helwan + unseen governorate & qualifier guards
    def test_04_geographical_accuracy_rejects_wrong_district_or_qualifier(self):
        q_warraq = "هل توجد أخبار عن حوادث أو حرائق في الوراق؟"
        helwan_fire = {
            "source_type": "newspaper",
            "article_id": 401,
            "title": "حريق هائل في حلوان",
            "chunks": ["اندلع حريق هائل داخل مصنع في منطقة حلوان بمحافظة القاهرة."],
        }
        res = assess_evidence(q_warraq, [helwan_fire])
        self.assertFalse(res.sufficient)

        # Unseen governorate pair: Mansoura vs Tanta
        tanta_news = {
            "source_type": "newspaper",
            "article_id": 402,
            "title": "حريق محدود في طنطا",
            "chunks": ["سيطرت قوات الإطفاء على حريق محدود داخل محل تجاري في طنطا بمحافظة الغربية."],
        }
        self.assertFalse(assess_evidence("هل وقع حريق في المنصورة؟", [tanta_news]).sufficient)

        # Gaza vs Sderot / Gaza envelope qualifier guard
        sderot_news = {
            "source_type": "newspaper",
            "article_id": 403,
            "title": "حريق مصنع في سديروت",
            "chunks": ["اندلع حريق داخل مصنع في مستوطنة سديروت بغلاف غزة دون إصابات."],
        }
        self.assertFalse(assess_evidence("ما آخر التطورات داخل غزة؟", [sderot_news]).sufficient)

    # 5. Question requiring YouTube evidence (metadata never treated as evidence)
    def test_05_youtube_metadata_never_used_as_evidence(self):
        metadata_only_video = {
            "source_type": "youtube",
            "source_id": "metaOnly01",
            "title": "حريق الوراق اليوم في الجيزة تفاصيل كاملة",
            "chunks": ["أهلاً بكم في برنامجنا الصباحي للحديث عن وصفات الطبخ والرياضة."],
        }
        self.assertFalse(
            assess_evidence("هل توجد أخبار عن حوادث أو حرائق في الوراق؟", [metadata_only_video]).sufficient
        )

    # 6. Newspaper + YouTube combined dual-source evidence
    def test_06_dual_source_merge_preserves_newspaper_and_youtube(self):
        newspapers = [
            {"source_type": "newspaper", "article_id": i, "source_id": str(i), "source_name": f"صحيفة {i}", "title": f"عنوان طويل ومختلف للخبر رقم {i} حول التضخم", "score": 0.9 - i * 0.02}
            for i in range(1, 6)
        ]
        youtube = [
            {"source_type": "youtube", "source_id": "yt1", "source_name": "إكسترا نيوز", "title": "تقرير فيديو عن التضخم والأسعار في مصر", "score": 0.72, "evidence_start_ms": 42000, "transcript_provenance": "youtube_auto_caption"}
        ]
        merged = _merge_dual_source_results(newspapers, youtube, top_k=5)
        types = {m["source_type"] for m in merged}
        self.assertEqual(types, {"newspaper", "youtube"})

    # 7-11. Consent workflow: approval required, distinct states, cancel, completed-insufficient vs sufficient
    def test_07_to_11_consent_workflow_states_and_honest_post_discovery(self):
        q = "هل توجد أخبار عن حوادث أو حرائق في الوراق؟"
        assessment = assess_evidence(q, [])
        # Pre-discovery requires explicit approval & strips trailing question mark in subject
        pre = _insufficient_evidence_result(
            question=q,
            assessment=assessment,
            discovery={
                "used": False,
                "discovery_sources": ["newspaper", "youtube"],
                "approval": {"token": "tok-123", "status": "pending", "approval_required": True},
            },
            target_date=None,
            governorate=None,
            category=None,
        )
        self.assertTrue(pre["approval_required"])
        self.assertTrue(pre["insufficient_evidence"])
        self.assertFalse(pre["evidence_found"])
        self.assertNotIn("؟»", pre["answer"])
        self.assertIn("قبل موافقتك", pre["answer"])

        # Post-discovery completed with NO usable transcript: distinct honest wording, no re-approval
        post = _insufficient_evidence_result(
            question=q,
            assessment=assessment,
            discovery={"used": True, "discovery_sources": ["newspaper", "youtube"]},
            target_date=None,
            governorate=None,
            category=None,
        )
        self.assertFalse(post["approval_required"])
        self.assertTrue(post["insufficient_evidence"])
        self.assertFalse(post["evidence_found"])
        self.assertIn("بعد البحث الإضافي", post["answer"])
        self.assertNotEqual(post["answer"], pre["answer"])

    # 12. Poor-quality / corrupted / incomplete ASR transcripts rejected; clean statements accepted
    def test_12_transcript_quality_rejects_corrupted_and_truncated_fragments(self):
        # Observed corrupted number fusion + truncated construct ending
        self.assertIsNotNone(
            transcript_excerpt_quality_issue(
                "واشار مدبولي الى ان المبادره ستقدم يوميا 4نص مليون وجبه ساخنه من خلال مطابخ صندوق."
            )
        )
        # Observed mid-clause start + truncated verb ending
        self.assertIsNotNone(
            transcript_excerpt_quality_issue(
                "مجلس الوزراء ان الحكومه تعمل على تنفيذ زياده المعاشات والاجور على مرحلتين اجراءات استثنائيه قبل رمضان تتضمن صرف."
            )
        )
        # Unseen ASR corruption & truncated endings
        self.assertIsNotNone(transcript_excerpt_quality_issue("اعلن الوزير توفير 3الاف فرصة عمل جديدة للشباب"))
        self.assertIsNotNone(transcript_excerpt_quality_issue("اكدت الوزارة استمرار العمل في المشروع في ظل"))
        # Clean coherent transcript excerpt passes
        self.assertIsNone(
            transcript_excerpt_quality_issue(
                "أكدت وزارة التضامن الاجتماعي صرف زيادة سنوية للمعاشات بنسبة لا تتجاوز 15% خلال العام المالي الجديد."
            )
        )
        # _overview_youtube_claim skips corrupted cue and selects clean neighboring statement
        yt_item = {
            "source_type": "youtube",
            "source_id": "ytQ1",
            "title": "نشرة أخبار",
            "_timed_chunks": [
                ("واشار مدبولي الى ان المبادره ستقدم يوميا 4نص مليون وجبه ساخنه من خلال مطابخ صندوق", 10000, 15000),
                ("أكدت وزارة التضامن الاجتماعي تقديم الدعم الغذائي والاجتماعي للأسر الأولى بالرعاية في المحافظات", 25000, 32000),
            ],
        }
        claim, start_ms, _end_ms = _overview_youtube_claim(yt_item, {"تضامن", "الاجتماعي"})
        self.assertIsNotNone(claim)
        self.assertNotIn("4نص", claim)
        self.assertEqual(start_ms, 25000)

    # 13. Recent video discussing an old event excluded from recent digests
    def test_13_recent_video_discussing_old_event_detected(self):
        old_year_video = {
            "source_type": "youtube",
            "published_at": "2026-12-07T10:00:00+02:00",
            "chunks": ["الموضوع بدأ في شهر يوليو سنة 2025 حين وقعت الأزمة في المعاشات."],
        }
        old_month_same_year = {
            "source_type": "youtube",
            "published_at": "2026-12-08T10:00:00+02:00",
            "chunks": ["في يناير 2026 صدر قرار قديم بشأن زيادة المعاشات خلال ذلك الشهر."],
        }
        genuinely_recent_video = {
            "source_type": "youtube",
            "published_at": "2026-12-08T10:00:00+02:00",
            "chunks": ["أعلن مجلس الوزراء اليوم في ديسمبر 2026 حزمة حماية اجتماعية جديدة."],
        }
        self.assertTrue(_video_discusses_older_event(old_year_video))
        self.assertTrue(_video_discusses_older_event(old_month_same_year, max_age_days=7))
        self.assertFalse(_video_discusses_older_event(genuinely_recent_video, max_age_days=7))

    # 14. Today vs last 7 days vs last 30 days + latest available date note
    def test_14_date_windows_and_latest_indexed_date_communication(self):
        w_today = parse_date_window("ما أخبار اليوم؟")
        w_yesterday = parse_date_window("ماذا حدث أمس؟")
        w_7d = parse_date_window("ما أبرز الأخبار خلال آخر 7 أيام؟")
        w_30d = parse_date_window("ما أخبار الاقتصاد منذ شهر؟")
        self.assertIn(w_today.preset, {"today", "last_24h"})
        self.assertEqual(w_yesterday.preset, "yesterday")
        self.assertEqual(w_7d.preset, "last_7d")
        self.assertEqual(w_30d.preset, "last_30d")

        # When today has no records, communicate latest indexed publication date
        res = _insufficient_evidence_result(
            question="ما أخبار اليوم؟",
            assessment=assess_evidence("ما أخبار اليوم؟", []),
            discovery={"used": False},
            target_date="2026-12-09",
            governorate=None,
            category=None,
            latest_available_date="2026-12-07",
        )
        self.assertIn("2026-12-07", res["answer"])

    # 15 & 16. Arabic keyboard-layout mistakes vs English & mixed-language preservation
    def test_15_and_16_keyboard_layout_and_english_preservation(self):
        self.assertEqual(detect_and_convert_english_keyboard_arabic("hofhv hg`if"), "اخبار الذهب")
        self.assertEqual(detect_and_convert_english_keyboard_arabic("hsuhv hg`if"), "اسعار الذهب")
        self.assertEqual(detect_and_convert_english_keyboard_arabic("hofhv lwv hgd,l"), "اخبار مصر اليوم")
        # Genuine English preserved
        self.assertEqual(
            detect_and_convert_english_keyboard_arabic("What are the latest gold prices in Egypt?"),
            "What are the latest gold prices in Egypt?",
        )
        self.assertEqual(
            detect_and_convert_english_keyboard_arabic("IMF report 2026"),
            "IMF report 2026",
        )
        # Already Arabic untouched
        self.assertEqual(detect_and_convert_english_keyboard_arabic("أخبار الذهب اليوم"), "أخبار الذهب اليوم")

    # 17. Follow-up questions & clean topic switching
    def test_17_followup_resolution_and_topic_switch(self):
        history = [
            {"role": "user", "content": "حالة الشارع المصري"},
            {"role": "assistant", "content": "أبرز التطورات الاجتماعية..."},
        ]
        resolved, used = resolve_conversational_followup("ماذا عن حالته منذ شهر", history)
        self.assertTrue(used)
        self.assertIn("الشارع المصري", resolved)
        self.assertIn("منذ شهر", resolved)

        # Unrelated new question must NOT inherit previous constraints
        new_q, used_new = resolve_conversational_followup("ما آخر أخبار محافظة أسيوط؟", history)
        self.assertFalse(used_new)
        self.assertNotIn("الشارع المصري", new_q)

    # 18 & 19. Claim/relation validation (match result & causes)
    def test_19_claim_and_relation_grounding(self):
        commentary_only = {
            "source_type": "newspaper",
            "article_id": 901,
            "title": "استعدادات مباراة الأهلي والزمالك",
            "chunks": ["تتجه الأنظار إلى ملعب القاهرة قبل انطلاق مباراة الأهلي والزمالك وسط حضور جماهيري كبير."],
        }
        actual_result = {
            "source_type": "newspaper",
            "article_id": 902,
            "title": "نتيجة مباراة الأهلي والزمالك",
            "chunks": ["انتهت مباراة الأهلي والزمالك بفوز الأهلي بهدفين مقابل هدف واحد."],
        }
        q_res = "ما نتيجة مباراة الأهلي والزمالك؟"
        self.assertFalse(assess_evidence(q_res, [commentary_only]).sufficient)
        self.assertTrue(assess_evidence(q_res, [actual_result]).sufficient)

        no_cause = {
            "source_type": "newspaper",
            "article_id": 903,
            "title": "ارتفاع أسعار الذهب",
            "chunks": ["شهدت محلات الصاغة إقبالا متوسطا من المواطنين خلال التعاملات المسائية على الذهب."],
        }
        with_cause = {
            "source_type": "newspaper",
            "article_id": 904,
            "title": "أسباب ارتفاع أسعار الذهب",
            "chunks": ["جاء ارتفاع أسعار الذهب بسبب صعود الأوقية عالميا وزيادة الطلب المحلي."],
        }
        q_cause = "ما أسباب ارتفاع أسعار الذهب؟"
        self.assertFalse(assess_evidence(q_cause, [no_cause]).sufficient)
        self.assertTrue(assess_evidence(q_cause, [with_cause]).sufficient)

    # 20. Collective same-video chunks & YouTube timestamp URLs
    def test_20_collective_video_chunks_and_timestamps(self):
        # Two chunks from the same video collectively satisfy subject + location + claim
        chunk_rows = [
            {
                "source_type": "youtube",
                "source_id": "vidColl1",
                "article_id": 5001,
                "title": "غير مستخدم",
                "chunk_text": "في منطقة الوراق بمحافظة الجيزة هرعت سيارات الإطفاء إلى موقع البلاغ.",
                "_timed_chunks": [("في منطقة الوراق بمحافظة الجيزة هرعت سيارات الإطفاء إلى موقع البلاغ.", 20000, 26000)],
            },
            {
                "source_type": "youtube",
                "source_id": "vidColl1",
                "article_id": 5001,
                "title": "غير مستخدم",
                "chunk_text": "وتمكنت الحماية المدنية من إخماد حريق المخزن دون خسائر في الأرواح.",
                "_timed_chunks": [("وتمكنت الحماية المدنية من إخماد حريق المخزن دون خسائر في الأرواح.", 27000, 34000)],
            },
        ]
        res = assess_evidence("هل توجد أخبار عن حوادث أو حرائق في الوراق؟", chunk_rows)
        self.assertTrue(res.sufficient)
        self.assertEqual(len(res.usable_items), 1)
        ts_url = _video_timestamp_url("https://www.youtube.com/watch?v=AbCdEfGh123", 118000)
        self.assertEqual(ts_url, "https://www.youtube.com/watch?v=AbCdEfGh123&t=118")

    # 21. Passing incidental temporal mention vs substantive coverage + LLM self-refutation guard
    def test_21_passing_incidental_mention_rejected_and_self_refutation_caught(self):
        # Observed failure: multi-chunk talk show has "تحقيق/أعلن" in an unrelated court-case
        # segment far away, and mentions "بعد حريق الوراق" purely as a calendar anchor
        passing_talkshow = {
            "source_type": "youtube",
            "source_id": "FQnxLCvufGQ",
            "title": "ناصر يكشف كواليس قضية مرتضى منصور",
            "chunks": [
                "أعلن المحامي في بداية الجلسة تفاصيل التحقيق في قضية المحكمة " + ("كلام طويل عن القضية في القاعة " * 12),
                "كنتوا انتم مانعينها من الظهور في الاعلام من 26 يوم من 28 يوم فجاه من يومين بعد حريق الوراق فجاه يسمح للسيده ادان بالظهور.",
            ],
        }
        res_passing = assess_evidence("هل توجد أخبار عن حوادث أو حرائق في الوراق؟", [passing_talkshow])
        self.assertFalse(res_passing.sufficient)
        self.assertEqual(res_passing.reason, "passing_incidental_mention")

        # Unseen passing mention in another governorate/topic
        unseen_passing = {
            "source_type": "youtube",
            "source_id": "talk99",
            "title": "برنامج حواري",
            "chunks": ["منذ حادث أسيوط الشهير قرر المذيع تغيير موعد الحلقة الأسبوعية."],
        }
        res_unseen = assess_evidence("هل توجد أخبار عن حوادث في أسيوط؟", [unseen_passing])
        self.assertFalse(res_unseen.sufficient)
        self.assertEqual(res_unseen.reason, "passing_incidental_mention")

        # Substantive follow-up mentioning "بعد حريق الوراق" WITH actual incident details MUST still pass
        substantive_after = {
            "source_type": "youtube",
            "source_id": "realWarraq",
            "title": "تغطية إخبارية",
            "chunks": [
                "بعد حريق الوراق انتقلت قوات الحماية المدنية وتمت السيطرة على النيران وفتحت النيابة تحقيقاً لمعرفة أسباب الواقعة."
            ],
        }
        self.assertTrue(
            assess_evidence("هل توجد أخبار عن حوادث أو حرائق في الوراق؟", [substantive_after]).sufficient
        )

        # Post-generation self-refutation safety net catches LLM non-answers
        self.assertTrue(
            _answer_declares_no_relevant_coverage(
                "• [1] في هذا الفيديو، لم يتم ذكر أي أخبار عن حوادث أو حرائق في الوراق."
            )
        )
        self.assertTrue(
            _answer_declares_no_relevant_coverage(
                "لا يتناول هذا التقرير تفاصيل حول أسعار الذهب في السوق المصري."
            )
        )
        self.assertTrue(
            _answer_declares_no_relevant_coverage(
                "• [1] الناقد الرياضي: لا تتوفر في الأخبار المرصودة حاليًا تفاصيل كافية "
                "حول هذا الموضوع، لكنه لا يذكر أي تطورات جديدة في صفقات اللاعبين."
            ),
            "Post-discovery answers that deny having enough details must become honest insufficiency",
        )
        self.assertFalse(
            _answer_declares_no_relevant_coverage(
                "• [1] اندلع حريق في مخزن بالوراق وتمكنت قوات الحماية المدنية من السيطرة عليه."
            )
        )
        self.assertFalse(
            _answer_declares_no_relevant_coverage(
                "ذكر التقرير تفاصيل جديدة عن صفقة انتقال اللاعب إلى الدوري الياباني."
            ),
            "A substantive answer that mentions new details must not be treated as a refusal",
        )

    # 22. Generalized incident coverage: direct report + court follow-up vs passing video vs non-incident place mention
    def test_22_incident_reporting_vs_passing_video_vs_non_incident_across_governorates(self):
        # Case A: Warraq (with ignored_terms=("حوادث",) simulating category auto-detection)
        q_warraq = "هل توجد أخبار عن حوادث أو حرائق في الوراق؟"
        direct_fire = {
            "source_type": "newspaper",
            "article_id": 7001,
            "source_name": "مصراوي",
            "published_at": "2026-11-25",
            "title": "اندلاع حريق كبير على الطريق الدائري في الوراق",
            "chunks": ["اندلع حريق في سيارة وقود على الطريق الدائري بمنطقة الوراق وسيطرت قوات الحماية المدنية على النيران."],
        }
        later_prosecution = {
            "source_type": "newspaper",
            "article_id": 7002,
            "source_name": "اليوم السابع",
            "published_at": "2026-11-30",
            "title": "آخر تطورات حادث الوراق وفق تحقيقات النيابة العامة",
            "chunks": ["أصدرت النيابة العامة بياناً حول تحقيقاتها في حادث الوراق وتسليم جثامين المتوفين."],
        }
        passing_video = {
            "source_type": "youtube",
            "source_id": "talkLong01",
            "article_id": 7003,
            "source_name": "قناة حوارية",
            "published_at": "2026-12-03",
            "title": "كواليس قضية أخرى لا علاقة لها بالوراق",
            "total_article_chunks": 520,
            "chunks": [
                "فجاه من يومين بالضبط بعد حريق الوراق يسمح للسيدة بالظهور في الاعلام",
                "يعني بعد ظهور او بعد حادثه الوراق وبعد غرق القاهره",
            ],
        }
        non_incident_warraq = {
            "source_type": "newspaper",
            "article_id": 7004,
            "source_name": "القاهرة 24",
            "published_at": "2026-12-05",
            "title": "افتتاح مركز شباب جديد وتطوير المدارس في الوراق",
            "chunks": ["افتتح محافظ الجيزة مركز شباب جديداً وعدداً من الفصول الدراسية في منطقة الوراق."],
        }

        res_w = assess_evidence(
            q_warraq,
            [passing_video, non_incident_warraq, direct_fire, later_prosecution],
            ignored_terms=("حوادث", "حادث"),
        )
        self.assertTrue(res_w.sufficient)
        usable_ids = {item["article_id"] for item in res_w.usable_items}
        self.assertEqual(usable_ids, {7001, 7002})
        self.assertNotIn(7003, usable_ids, "Unrelated video with passing reference must be rejected")
        self.assertNotIn(7004, usable_ids, "Non-incident article mentioning place must be rejected")

        # Case B: Unseen governorate + unseen incident type (Alexandria collapse / accidents)
        q_alex = "هل توجد أخبار عن حوادث أو انهيارات في الإسكندرية؟"
        alex_collapse = {
            "source_type": "newspaper",
            "article_id": 8001,
            "source_name": "الشروق",
            "published_at": "2026-12-01",
            "title": "انهيار عقار قديم في الإسكندرية وقوات الحماية المدنية تبحث عن مصابين",
            "chunks": ["شهدت محافظة الإسكندرية انهيار عقار مكون من أربعة طوابق ودفعت الحماية المدنية بسيارات الإسعاف."],
        }
        alex_court = {
            "source_type": "newspaper",
            "article_id": 8002,
            "source_name": "المصري اليوم",
            "published_at": "2026-12-06",
            "title": "النيابة العامة تأمر بحبس مالك العقار في حادث الإسكندرية",
            "chunks": ["قررت النيابة العامة حبس المتهم أربعة أيام على ذمة التحقيقات في حادث الإسكندرية."],
        }
        alex_passing_video = {
            "source_type": "youtube",
            "source_id": "talkAlex99",
            "article_id": 8003,
            "source_name": "برنامج رياضي",
            "published_at": "2026-12-07",
            "title": "تحليل مباراة الدوري الممتاز",
            "total_article_chunks": 240,
            "chunks": ["من يومين بالضبط بعد حادث الإسكندرية قرر النادي تأجيل المؤتمر الصحفي."],
        }
        alex_non_incident = {
            "source_type": "newspaper",
            "article_id": 8004,
            "source_name": "اليوم السابع",
            "published_at": "2026-12-07",
            "title": "انطلاق مهرجان السينما في الإسكندرية بمشاركة فنانين",
            "chunks": ["انطلقت فعاليات مهرجان السينما في محافظة الإسكندرية بحضور واسع من الفنانين."],
        }

        res_a = assess_evidence(
            q_alex,
            [alex_passing_video, alex_non_incident, alex_collapse, alex_court],
            ignored_terms=("حوادث", "حادث"),
        )
        self.assertTrue(res_a.sufficient)
        usable_alex_ids = {item["article_id"] for item in res_a.usable_items}
        self.assertEqual(usable_alex_ids, {8001, 8002})

    # 23. Conjunction-prefixed Arabic interrogatives ("وما", "وهل", "وكيف", "فما") never become entities
    def test_23_conjunction_prefixed_interrogatives_ignored_in_followups(self):
        for q, expected_loc in (
            ("وما آخر أخبار محافظة أسيوط؟", "اسيوط"),
            ("وهل توجد تطورات في المنيا؟", "منيا"),
            ("فما أحدث المستجدات في أسوان؟", "اسوان"),
        ):
            terms = extract_question_terms(q)
            self.assertNotIn("وما", terms.entity_terms)
            self.assertNotIn("وهل", terms.entity_terms)
            self.assertNotIn("فما", terms.entity_terms)
            self.assertIn(expected_loc, terms.location_terms)
            art = {
                "source_type": "newspaper",
                "article_id": 9101,
                "title": f"حملة خدمية وتنموية في محافظة {expected_loc}",
                "chunks": [f"شهدت محافظة {expected_loc} اليوم حملة موسعة لتحسين الخدمات للمواطنين."],
            }
            self.assertTrue(assess_evidence(q, [art]).sufficient)

    # 24. Sensational tabloid YouTube rejection, range-first gold answer, and LLM self-refutation guard
    def test_24_tabloid_youtube_rejected_and_gold_range_lead(self):
        from unittest.mock import patch
        from src.rag_engine import _answer_declares_no_relevant_coverage, _build_gold_price_answer
        from src.youtube_on_demand_config import OnDemandDiscoveryConfig
        from src.youtube_on_demand_discovery import VideoCandidate, select_candidates

        # A. Tabloid storytelling YouTube video must be rejected by evidence assessment
        tabloid_video = {
            "source_type": "youtube",
            "source_id": "tabloid01",
            "article_id": 9201,
            "source_name": "قناة أصل الحكاية",
            "published_at": "2026-12-09",
            "title": "القبض على أكبر شبكة تبادل الزوجات بأسيوط والنهاية أبكت رجال الطب الشرعي",
            "chunks": [
                "القصة بدأت في محافظة أسيوط والنهاية هتصدمك لما سمعت صوت آهات وهمهمة أثناء العلاقة المحرمة."
            ],
        }
        legitimate_video = {
            "source_type": "youtube",
            "source_id": "news01",
            "article_id": 9202,
            "source_name": "القاهرة الإخبارية",
            "published_at": "2026-12-09",
            "title": "نشرة أخبار المحافظات: مشروعات تنموية جديدة في أسيوط",
            "chunks": [
                "افتتح محافظ أسيوط اليوم عددا من المشروعات التنموية والخدمية في مراكز المحافظة لتطوير المرافق العامة."
            ],
        }
        res_tabloid_only = assess_evidence("ما آخر أخبار محافظة أسيوط؟", [tabloid_video])
        self.assertFalse(res_tabloid_only.sufficient)
        res_mixed = assess_evidence("ما آخر أخبار محافظة أسيوط؟", [tabloid_video, legitimate_video])
        self.assertTrue(res_mixed.sufficient)
        self.assertEqual([item["article_id"] for item in res_mixed.usable_items], [9202])

        # B. On-demand discovery select_candidates skips sensational tabloid candidates before acquisition
        candidates = [
            VideoCandidate(
                video_id="tabloid01",
                title="كارثة تهز مصر والنهاية أبكت الجميع في المنصورة",
                channel_title="أصل الحكاية",
                final_score=0.95,
            ),
            VideoCandidate(
                video_id="news02",
                title="تطورات المشروعات الخدمية في محافظة المنصورة",
                channel_title="أخبار مصر",
                final_score=0.72,
            ),
        ]
        with patch("src.youtube_on_demand_discovery.get_video_knowledge_states", return_value={}):
            selection = select_candidates(candidates, config=OnDemandDiscoveryConfig(min_relevance=0.2))
        self.assertEqual([c.video_id for c in selection["selected"]], ["news02"])
        self.assertTrue(
            any(
                s["video_id"] == "tabloid01" and s["reason"] == "sensational_tabloid_clickbait"
                for s in selection["skipped"]
            )
        )

        # C. Multi-day range gold answer leads with range comparison; single-day leads with latest price
        gold_docs = [
            {
                "article_id": 9301,
                "source_type": "youtube",
                "source_name": "شاهد أسعار الذهب",
                "title": "أسعار الذهب اليوم 9 ديسمبر 2026",
                "published_at": "2026-12-09T10:00:00Z",
                "chunks": ["عيار 21 سجل 5955 جنيه وعيار 18 سجل 5105 جنيه وعيار 24 سجل 6805 جنيه."],
            },
            {
                "article_id": 9302,
                "source_type": "newspaper",
                "source_name": "اليوم السابع",
                "title": "أسعار الذهب 3 ديسمبر 2026",
                "published_at": "2026-12-03T10:00:00Z",
                "chunks": ["سجل سعر الذهب عيار 21 نحو 5765 جنيها للجرام في التعاملات الصباحية."],
            },
        ]
        from datetime import datetime, timezone
        fixed_now = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
        range_ans = _build_gold_price_answer(
            gold_docs,
            requested_window_label="آخر 7 أيام",
            now=fixed_now,
        )
        self.assertIsNotNone(range_ans)
        self.assertTrue(range_ans["answer"].startswith("خلال آخر 7 أيام"))
        self.assertIn("5,765", range_ans["answer"])
        self.assertIn("5,955", range_ans["answer"])

        today_ans = _build_gold_price_answer(
            gold_docs,
            requested_window_label="اليوم",
            now=fixed_now,
        )
        self.assertIsNotNone(today_ans)
        self.assertIn("5,955", today_ans["answer"])
        self.assertFalse(today_ans["answer"].startswith("خلال"))

        # D. LLM self-refutation guard catches video self-denials without false positives
        self.assertTrue(
            _answer_declares_no_relevant_coverage(
                "لا تتوفر في الفيديو الوارد فعليًا تفاصيل كافية حول أخبار محافظة أسيوط."
            )
        )
        self.assertTrue(
            _answer_declares_no_relevant_coverage(
                "الفيديو يتناول قصة شخصية لكنه لا يقدم معلومات محددة عن محافظة أسيوط."
            )
        )
        self.assertFalse(
            _answer_declares_no_relevant_coverage(
                "أكدت الوزارة أن المشروع لا يقدم وجبات فقط بل خدمات طبية أيضًا."
            )
        )

    # 25. Subject stemmer never corrupts words via substring synonym collisions or bare و/ف stripping
    def test_25_subject_stemmer_no_substring_synonym_corruption(self):
        from src.rag_engine import _extract_subject_stems

        # Substring collisions that previously corrupted retrieval into water/bread/tomatoes/rice
        self.assertEqual(_extract_subject_stems({"الباميه"}), ["باميه"])
        self.assertEqual(_extract_subject_stems({"التنمية"}), ["تنميه"])
        self.assertEqual(_extract_subject_stems({"المعيشة"}), ["معيشه"])
        self.assertEqual(_extract_subject_stems({"سقوط"}), ["سقوط"])
        self.assertEqual(_extract_subject_stems({"المركز"}), ["مركز"])
        # Root letters و/ف without definite article must never be stripped
        self.assertEqual(_extract_subject_stems({"فلسطين"}), ["فلسطين"])
        self.assertEqual(_extract_subject_stems({"وقود"}), ["وقود"])
        self.assertEqual(_extract_subject_stems({"فيوم"}), ["فيوم"])
        # True colloquial commodity matches still expand cleanly
        self.assertIn("باذنجان", _extract_subject_stems({"البتنجان"}))
        self.assertIn("مياه", _extract_subject_stems({"ميه"}))
        self.assertIn("دواجن", _extract_subject_stems({"الفراخ"}))
        self.assertIn("خبز", _extract_subject_stems({"العيش"}))

    # 26. "Who is X" biographical/role evidence cues, newspaper discovery non-deadlock, and gaming clip filter
    def test_26_who_is_person_cues_and_on_demand_discovery_guards(self):
        from unittest.mock import patch
        from src.newspaper_on_demand_discovery import (
            NewspaperDiscoveryConfig,
            discover_and_acquire_newspapers,
        )
        from src.youtube_on_demand_config import OnDemandDiscoveryConfig
        from src.youtube_on_demand_discovery import VideoCandidate, select_candidates

        # A. "من هو <public figure>" accepts articles describing athletes/coaches/artists/scientists
        for q, title, chunk in (
            (
                "من هو عصام الحضري",
                "حمادة صدقي: عصام الحضري مستمر مع المنتخب الأولمبي",
                "أكد حمادة صدقي أن عصام الحضري مستمر في منصبه مدرب حراس المنتخب الأولمبي خلال الفترة المقبلة.",
            ),
            (
                "من هو أحمد زويل",
                "ذكرى رحيل العالم المصري أحمد زويل",
                "أحيت مكتبة الإسكندرية ذكرى العالم المصري الدكتور أحمد زويل الحائز على جائزة نوبل في الكيمياء.",
            ),
            (
                "من هو إياد الموجي",
                "لقاء مع صانع المحتوى إياد الموجي",
                "استضاف البرنامج صانع المحتوى الكوميدي إياد الموجي للحديث عن أعماله الأخيرة.",
            ),
        ):
            item = {
                "source_type": "newspaper",
                "article_id": 9401,
                "title": title,
                "chunks": [chunk],
            }
            ea = assess_evidence(q, [item])
            self.assertTrue(ea.sufficient, f"Expected sufficient for {q}, got {ea.reason}")

        # B. Newspaper on-demand discovery must NOT deadlock on articles already seen in Pass 1
        seen_article = [{"id": 555, "title": "خبر سابق غير كافٍ", "canonical_url": "https://example.com/555"}]
        with patch("src.newspaper_on_demand_discovery._existing_matching_articles", return_value=seen_article), \
             patch("src.newspaper_on_demand_discovery._search_candidates", return_value=([], [])) as mock_search:
            res = discover_and_acquire_newspapers(
                "من هو عصام الحضري",
                terms=extract_question_terms("من هو عصام الحضري"),
                config=NewspaperDiscoveryConfig(enabled=True, max_acquisitions=2),
                db_config={},
                exclude_article_ids={555},
            )
            self.assertTrue(mock_search.called, "Must search Bing News when existing rows were already seen in Pass 1")
            self.assertNotEqual(res["reason"], "reused_existing_newspaper_evidence")

        # C. YouTube on-demand discovery skips video-game gameplay clips for news queries,
        #    while still allowing them if the user explicitly asks about the game.
        candidates = [
            VideoCandidate(
                video_id="game01",
                title="تجربة الاسطورة عصام الحضري #efootballmobile",
                channel_title="Leo Mina",
                final_score=0.92,
            ),
            VideoCandidate(
                video_id="news03",
                title="تقرير خاص عن مسيرة عصام الحضري مع منتخب مصر",
                channel_title="أون تايم سبورتس",
                final_score=0.78,
            ),
        ]
        with patch("src.youtube_on_demand_discovery.get_video_knowledge_states", return_value={}):
            sel_news = select_candidates(
                candidates,
                config=OnDemandDiscoveryConfig(min_relevance=0.2),
                question="من هو عصام الحضري",
            )
            self.assertEqual([c.video_id for c in sel_news["selected"]], ["news03"])
            self.assertTrue(
                any(
                    s["video_id"] == "game01" and s["reason"] == "gaming_entertainment_non_news"
                    for s in sel_news["skipped"]
                )
            )
            sel_game = select_candidates(
                candidates,
                config=OnDemandDiscoveryConfig(min_relevance=0.2),
                question="تجربة عصام الحضري في لعبة efootball",
            )
            self.assertEqual([c.video_id for c in sel_game["selected"]], ["game01", "news03"])

    # 27. Egyptian conversational fillers ("طب", "طيب", "يعني") and subject-first numeric quote selection
    def test_27_colloquial_fillers_and_subject_first_numeric_quote(self):
        from src.rag_engine import _extract_query_tokens, _select_numeric_text_evidence

        # A. "طب" at start is conversational filler, NOT medicine; "كلية الطب" / "الطب البشري" stays medical
        terms_colloquial = extract_question_terms("طب فى حوادث جديده؟")
        self.assertNotIn("طب", terms_colloquial.entity_terms)
        self.assertNotIn("طب", terms_colloquial.subject_terms)
        self.assertIn("حوادث", terms_colloquial.claim_terms)

        terms_medical = extract_question_terms("ما أخبار كلية الطب في القاهرة؟")
        self.assertIn("طب", terms_medical.entity_terms)

        terms_filler2 = extract_question_terms("طيب يعني ممكن تقولي اخبار التعليم ايه؟")
        self.assertNotIn("طيب", terms_filler2.entity_terms)
        self.assertNotIn("يعني", terms_filler2.entity_terms)
        self.assertNotIn("ممكن", terms_filler2.entity_terms)

        # B. Subject-first numeric quote picks the exact requested commodity price (okra=60, garlic=35)
        #    over an earlier sentence with more digits for unrelated items (tomatoes/potatoes/onions).
        item = {
            "source_type": "newspaper",
            "title": "أسعار الخضار اليوم الجمعة.. البامية تسجل 60 جنيها والثوم 35 جنيها",
            "summary_generated": "سجلت أسعار الخضار الأساسية في سوق العبور: الطماطم بين 7 و15 جنيها، والبطاطس بين 20 و27 جنيها، والبصل بين 17 و20 جنيها.",
            "chunks": [
                "سجلت أسعار الخضار الأساسية في سوق العبور: الطماطم بين 7 و15 جنيها، والبطاطس بين 20 و27 جنيها، والبصل بين 17 و20 جنيها."
            ],
        }
        quote, _, _ = _select_numeric_text_evidence(item, _extract_query_tokens("اسعار الباميه"))
        self.assertIn("البامية", quote)
        self.assertIn("60", quote)

        quote_garlic, _, _ = _select_numeric_text_evidence(item, _extract_query_tokens("سعر الثوم"))
        self.assertIn("الثوم", quote_garlic)
        self.assertIn("35", quote_garlic)

    # 28. Definite-article & elliptical follow-ups anchor on the active topic without mixing unrelated incidents
    def test_28_definite_and_elliptical_followups_preserve_active_topic(self):
        from src.query_router import resolve_conversational_followup

        # A. Warraq 3-turn chain
        h1 = [
            {"role": "user", "content": "هل توجد أخبار عن حوادث أو حرائق في الوراق؟"},
            {"role": "assistant", "content": "اندلاع حريق كبير في طريق الوراق."},
        ]
        r2, used2 = resolve_conversational_followup("وما أسباب الحادث؟", h1)
        self.assertTrue(used2)
        self.assertIn("الوراق", r2)
        self.assertIn("أسباب", r2)

        h2 = h1 + [
            {"role": "user", "content": "وما أسباب الحادث؟"},
            {"role": "assistant", "content": "انقطاع كابل الضغط العالي وحادث شاحنة وقود."},
        ]
        r3, used3 = resolve_conversational_followup("وهل هناك تحقيقات من النيابة؟", h2)
        self.assertTrue(used3)
        self.assertIn("الوراق", r3)
        self.assertIn("النيابة", r3)

        # Evidence assessment on Turn 2 & Turn 3 rejects Sohag/Minya/Alexandria and accepts Warraq
        sohag = {
            "source_type": "newspaper",
            "article_id": 9501,
            "title": "سقوط 3 شقيقات من الطابق الرابع في سوهاج وبيان أسباب الحادث",
            "chunks": ["تواصل الجهات المعنية في سوهاج التحقيق لكشف أسباب الحادث."],
        }
        warraq_cause = {
            "source_type": "newspaper",
            "article_id": 9502,
            "title": "هل تسببت إنارة الدائري في حادث الوراق؟",
            "chunks": ["كان السبب وراء حادث الوراق انقطاع كابل الضغط العالي واصطدام شاحنة وقود."],
        }
        ea2 = assess_evidence(r2, [sohag, warraq_cause])
        self.assertTrue(ea2.sufficient)
        self.assertEqual([i["article_id"] for i in ea2.usable_items], [9502])

        alex_prosecution = {
            "source_type": "newspaper",
            "article_id": 9503,
            "title": "النيابة الإدارية تحقق في انهيار عقار بالإسكندرية",
            "chunks": ["باشرت النيابة الإدارية تحقيقاتها في واقعة انهيار عقار بالإسكندرية."],
        }
        warraq_prosecution = {
            "source_type": "newspaper",
            "article_id": 9504,
            "title": "آخر تطورات حادث الوراق وفق تحقيقات النيابة العامة",
            "chunks": ["أصدرت النيابة العامة بيانا تفصيليا حول تحقيقاتها في حادث الوراق."],
        }
        ea3 = assess_evidence(r3, [alex_prosecution, warraq_prosecution])
        self.assertTrue(ea3.sufficient)
        self.assertEqual([i["article_id"] for i in ea3.usable_items], [9504])

        # B. Unseen governorate & unseen sports match follow-ups
        h_alex = [{"role": "user", "content": "ما أخبار انهيار عقار في الإسكندرية؟"}]
        r_alex1, u_alex1 = resolve_conversational_followup("وما تفاصيل الواقعة؟", h_alex)
        self.assertTrue(u_alex1)
        self.assertIn("الإسكندرية", r_alex1)
        r_alex2, u_alex2 = resolve_conversational_followup(
            "وكم عدد الضحايا؟",
            h_alex + [{"role": "user", "content": "وما تفاصيل الواقعة؟"}],
        )
        self.assertTrue(u_alex2)
        self.assertIn("الإسكندرية", r_alex2)

        h_match = [{"role": "user", "content": "ماذا قالت التقارير عن مباراة المغرب والنيجر؟"}]
        r_match, u_match = resolve_conversational_followup("ما نتيجة المباراة؟", h_match)
        self.assertTrue(u_match)
        self.assertIn("المغرب", r_match)

        # C. Topic switches must NOT be hijacked as follow-ups
        for new_topic in (
            "وما آخر أخبار محافظة أسيوط؟",
            "وما أسعار الدولار؟",
            "ما أسباب حادث قطار الصعيد؟",
        ):
            res_q, used = resolve_conversational_followup(new_topic, h2)
            self.assertFalse(used, f"Topic switch should not be treated as follow-up: {new_topic} -> {res_q}")

    # 29. Short domain-only follow-ups ("والاقتصاد؟", "طب والرياضة؟", "وماذا عن الصحة؟")
    #     pass the pre-retrieval gate when anchored in history and route to broad_domain.
    def test_29_domain_only_followups_pass_gate_and_route(self):
        from unittest.mock import patch
        from src.query_router import resolve_conversational_followup, route_query
        from src.rag_engine import FORMAL_INVALID_REPLY, answer_question_with_rag

        social_history = [
            {"role": "user", "content": "ما هي الأوضاع الاجتماعية في مصر؟"},
            {"role": "assistant", "content": "أبرز التطورات في المجال الاجتماعي في مصر..."},
        ]
        for followup_q, expected_domain in (
            ("والاقتصاد؟", "economy"),
            ("طب والرياضة؟", "sports"),
            ("وماذا عن الصحة؟", "health"),
        ):
            resolved, used = resolve_conversational_followup(followup_q, social_history)
            self.assertTrue(used, f"Expected domain follow-up for {followup_q}")
            routed = route_query(resolved, history=social_history, allow_llm_fallback=False)
            self.assertEqual(routed.domain, expected_domain)
            self.assertTrue(routed.broad_domain)

            # End-to-end through answer_question_with_rag (mocked retrieval) must NOT return FORMAL_INVALID_REPLY
            sample_item = {
                "article_id": 9601,
                "title": f"تطورات جديدة في قطاع {expected_domain} في مصر",
                "source_name": "الأهرام",
                "source_type": "newspaper",
                "category": routed.category or "اقتصاد",
                "published_at": "2026-12-08",
                "canonical_url": "https://example.com/9601",
                "summary_generated": "أعلنت الجهات المعنية في مصر عن تطورات جديدة ومهمة خلال الأسبوع الجاري.",
                "chunks": ["أعلنت الجهات المعنية في مصر عن تطورات جديدة ومهمة خلال الأسبوع الجاري."],
                "score": 1.0,
            }
            with patch("src.rag_engine.hybrid_retrieve", return_value=[sample_item]):
                out = answer_question_with_rag(followup_q, history=social_history)
            self.assertNotEqual(out.get("answer"), FORMAL_INVALID_REPLY)
            self.assertTrue(out.get("sources"))

        # Without history, bare "والاقتصاد؟" is still rejected as incomplete
        out_no_hist = answer_question_with_rag("والاقتصاد؟", history=None)
        self.assertEqual(out_no_hist.get("answer"), FORMAL_INVALID_REPLY)

    # 30. Dual-entity comparison follow-ups ("قارن بينهما") & bank-name location false-positive guard
    def test_30_dual_comparison_followup_and_bank_location_guard(self):
        from src.query_router import resolve_conversational_followup

        # A. "بنك الإسكندرية" / "بنك القاهرة" in a national dollar-rate table is NOT local governorate news
        bank_dollar_article = {
            "source_type": "newspaper",
            "article_id": 9701,
            "title": "ثبات سعر الدولار مقابل الجنيه في البنوك اليوم",
            "chunks": [
                "استقر سعر الدولار في البنك الأهلي المصري، وبنك مصر، وبنك القاهرة، وبنك الإسكندرية عند 48 جنيها."
            ],
        }
        real_alex_article = {
            "source_type": "newspaper",
            "article_id": 9702,
            "title": "النيابة الإدارية تحقق في انهيار عقار بالعطارين بالإسكندرية",
            "chunks": ["باشرت النيابة الإدارية تحقيقات في واقعة انهيار عقار في الإسكندرية."],
        }
        ea_alex = assess_evidence("ما آخر أخبار الإسكندرية؟", [bank_dollar_article, real_alex_article])
        self.assertTrue(ea_alex.sufficient)
        self.assertEqual([i["article_id"] for i in ea_alex.usable_items], [9702])

        # Asking explicitly about Bank of Alexandria STILL accepts the bank article
        ea_bank = assess_evidence("ما سعر الدولار في بنك الإسكندرية؟", [bank_dollar_article])
        self.assertTrue(ea_bank.sufficient)

        # B. "قارن بينهما" after Alexandria + Cairo resolves to dual-governorate comparison
        h_govs = [
            {"role": "user", "content": "ما آخر أخبار الإسكندرية؟"},
            {"role": "assistant", "content": "أخبار الإسكندرية..."},
            {"role": "user", "content": "وماذا عن القاهرة؟"},
            {"role": "assistant", "content": "أخبار القاهرة..."},
        ]
        resolved, used = resolve_conversational_followup("قارن بينهما", h_govs)
        self.assertTrue(used)
        self.assertIn("قارن", resolved)
        self.assertIn("الإسكندرية", resolved)
        self.assertIn("القاهرة", resolved)

        # Evidence assessment accepts one Alexandria article + one Cairo article collectively
        real_cairo_article = {
            "source_type": "newspaper",
            "article_id": 9703,
            "title": "محافظة القاهرة تعلن خطة تطوير الطرق الجديدة",
            "chunks": ["أعلنت محافظة القاهرة اليوم تنفيذ خطة موسعة لتطوير المحاور المرورية."],
        }
        ea_comp = assess_evidence(resolved, [real_alex_article, real_cairo_article])
        self.assertTrue(ea_comp.sufficient)
        self.assertEqual({i["article_id"] for i in ea_comp.usable_items}, {9702, 9703})
        self.assertNotIn("قارن", ea_comp.terms.entity_terms)

        # C. Works for unseen governorates too (Aswan vs Luxor)
        h_upper = [
            {"role": "user", "content": "ما آخر أخبار أسوان؟"},
            {"role": "user", "content": "وماذا عن الأقصر؟"},
        ]
        r_up, u_up = resolve_conversational_followup("ما الفرق بينهما؟", h_upper)
        self.assertTrue(u_up)
        self.assertIn("أسوان", r_up)
        self.assertIn("الأقصر", r_up)


if __name__ == "__main__":
    unittest.main()
