"""Deterministic regression tests for Egyptian sports scope, cross-category
contamination prevention, YouTube transcript quality, and 7-day date coverage.

Reproduces the exact observed failure on "طب والرياضة؟" (where Atletico Madrid,
USD exchange rates, Morocco vs. Niger, and Gold/US Fed videos leaked into an
Egyptian sports overview alongside Al Ahly and Zamalek) without calling live APIs.
"""
from __future__ import annotations

import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.rag_engine import (
    _build_domain_overview_answer,
    _item_matches_domain,
    answer_question_with_rag,
)
from src.rag_evidence_assessment import assess_evidence

CAIRO_TZ = ZoneInfo("Africa/Cairo")
FIXED_NOW = datetime(2026, 12, 9, 15, 0, tzinfo=CAIRO_TZ)

PRIOR_HISTORY = [
    {"role": "user", "content": "ما هي الأوضاع الاجتماعية في مصر؟"},
    {"role": "assistant", "content": "أبرز التطورات في المجال الاجتماعي في مصر..."},
]


def _al_ahly_article(pub: str = "2026-12-06T12:00:00+02:00") -> dict:
    return {
        "article_id": 8101,
        "source_type": "newspaper",
        "source_id": "https://example.invalid/ahly-asko",
        "canonical_url": "https://example.invalid/ahly-asko",
        "source_name": "اليوم السابع",
        "category": "رياضة",
        "title": "الأهلي يستعد لمواجهة أسكو كارا في دوري أبطال أفريقيا بالقاهرة",
        "summary_generated": "اختتم النادي الأهلي تدريباته في القاهرة استعدادا لمواجهة فريق أسكو كارا التوجولي في بطولة دوري أبطال أفريقيا.",
        "chunks": [
            "اختتم النادي الأهلي تدريباته في القاهرة استعدادا لمواجهة فريق أسكو كارا التوجولي في بطولة دوري أبطال أفريقيا."
        ],
        "published_at": pub,
        "score": 0.92,
    }


def _zamalek_dunga_article(pub: str = "2026-12-05T14:30:00+02:00") -> dict:
    return {
        "article_id": 8102,
        "source_type": "newspaper",
        "source_id": "https://example.invalid/zamalek-dunga",
        "canonical_url": "https://example.invalid/zamalek-dunga",
        "source_name": "الشروق",
        "category": "رياضة",
        "title": "دونجا يؤكد جاهزية الزمالك لمنافسات الدوري المصري",
        "summary_generated": "أكد نبيل عماد دونجا لاعب نادي الزمالك أن الفريق يركز على حصد النقاط في مشوار الدوري المصري الممتاز.",
        "chunks": [
            "أكد نبيل عماد دونجا لاعب نادي الزمالك أن الفريق يركز على حصد النقاط في مشوار الدوري المصري الممتاز."
        ],
        "published_at": pub,
        "score": 0.89,
    }


def _atletico_simeone_article(pub: str = "2026-12-09T11:00:00+02:00") -> dict:
    return {
        "article_id": 8103,
        "source_type": "newspaper",
        "source_id": "https://example.invalid/atletico-simeone",
        "canonical_url": "https://example.invalid/atletico-simeone",
        "source_name": "في الجول",
        "category": "رياضة",
        "title": "دييجو سيميوني يعلق على فوز أتلتيكو مدريد في الدوري الإسباني",
        "summary_generated": "أكد الأرجنتيني دييجو سيميوني مدرب أتلتيكو مدريد سعادته بأداء لاعبيه خلال المباراة الأخيرة في الدوري الإسباني.",
        "chunks": [
            "أكد الأرجنتيني دييجو سيميوني مدرب أتلتيكو مدريد سعادته بأداء لاعبيه خلال المباراة الأخيرة في الدوري الإسباني."
        ],
        "published_at": pub,
        "score": 0.94,
    }


def _usd_bank_ahly_video(pub: str = "2026-12-09T10:00:00+02:00") -> dict:
    text = (
        "سجل سعر الدولار اليوم في البنك الأهلي المصري 48 جنيها للشراء و48.10 جنيها للبيع "
        "في تعاملات البنوك المصرية صباح اليوم."
    )
    return {
        "article_id": 8104,
        "source_type": "youtube",
        "source_id": "yt-usd-bank-ahly",
        "canonical_url": "https://www.youtube.com/watch?v=yt-usd-bank-ahly",
        "source_name": "سعر الدولار اليوم",
        "category": "youtube",
        "title": "سعر الدولار اليوم في البنك الأهلي المصري وبنك مصر",
        "summary_generated": "",
        "chunks": [text],
        "_timed_chunks": [(text, 5000, 18000)],
        "published_at": pub,
        "score": 0.91,
        "transcript_provenance": "youtube_auto_caption",
        "transcript_language": "ar",
        "evidence_start_ms": 5000,
        "evidence_end_ms": 18000,
    }


def _gold_fed_video(pub: str = "2026-12-09T09:30:00+02:00") -> dict:
    text = (
        "سجلت أسعار الذهب اليوم عيار 21 نحو 5955 جنيها للجرام وسط ترقب قرار الاحتياطي الفيدرالي الأمريكي بكرة "
        "بشأن أسعار الفائدة وتأثيره على الأسواق العالمية."
    )
    return {
        "article_id": 8105,
        "source_type": "youtube",
        "source_id": "yt-gold-fed-bokra",
        "canonical_url": "https://www.youtube.com/watch?v=yt-gold-fed-bokra",
        "source_name": "أخبار الذهب والاقتصاد",
        "category": "youtube",
        "title": "أسعار الذهب اليوم وقرار الفيدرالي الأمريكي",
        "summary_generated": "",
        "chunks": [text],
        "_timed_chunks": [(text, 12000, 26000)],
        "published_at": pub,
        "score": 0.90,
        "transcript_provenance": "youtube_auto_caption",
        "transcript_language": "ar",
        "evidence_start_ms": 12000,
        "evidence_end_ms": 26000,
    }


def _morocco_niger_video(pub: str = "2026-12-08T16:00:00+02:00", with_egypt_link: bool = False) -> dict:
    if with_egypt_link:
        text = (
            "أدار طاقم تحكيم مصري بقيادة أمين عمر مباراة منتخب المغرب أمام منتخب النيجر "
            "في تصفيات كأس الأمم الأفريقية والتي انتهت بفوز المغرب بهدفين دون رد."
        )
    else:
        text = (
            "حقق منتخب المغرب الفوز على منتخب النيجر بخمسة أهداف مقابل هدف في المباراة التي جمعتهما "
            "ضمن التصفيات الأفريقية المؤهلة للبطولة."
        )
    return {
        "article_id": 8106 if not with_egypt_link else 8116,
        "source_type": "youtube",
        "source_id": "yt-morocco-niger" if not with_egypt_link else "yt-morocco-niger-eg",
        "canonical_url": "https://www.youtube.com/watch?v=yt-morocco-niger",
        "source_name": "ملخصات الكرة الأفريقية",
        "category": "youtube",
        "title": "ملخص مباراة المغرب والنيجر في التصفيات الأفريقية",
        "summary_generated": "",
        "chunks": [text],
        "_timed_chunks": [(text, 3000, 17000)],
        "published_at": pub,
        "score": 0.88,
        "transcript_provenance": "youtube_auto_caption",
        "transcript_language": "ar",
        "evidence_start_ms": 3000,
        "evidence_end_ms": 17000,
    }


def _corrupted_egypt_sports_video(pub: str = "2026-12-08T12:00:00+02:00") -> dict:
    bad_text = "النادي الأهلي 4نص هدف في المباراة على ملعب القاهرة حيث يتضمن صرف"
    return {
        "article_id": 8107,
        "source_type": "youtube",
        "source_id": "yt-corrupted-ahly",
        "canonical_url": "https://www.youtube.com/watch?v=yt-corrupted-ahly",
        "source_name": "ملخصات رياضية",
        "category": "youtube",
        "title": "أخبار الأهلي في الدوري المصري",
        "summary_generated": "",
        "chunks": [bad_text],
        "_timed_chunks": [(bad_text, 2000, 9000)],
        "published_at": pub,
        "score": 0.93,
        "transcript_provenance": "youtube_auto_caption",
        "transcript_language": "ar",
        "evidence_start_ms": 2000,
        "evidence_end_ms": 9000,
    }


def _valid_egypt_sports_video(pub: str = "2026-12-07T18:00:00+02:00") -> dict:
    good_text = (
        "أعلن اتحاد الكرة المصري مواعيد مباريات منتخب مصر في التصفيات الأفريقية المقبلة "
        "بقيادة المدير الفني حسام حسن على استاد القاهرة الدولي."
    )
    return {
        "article_id": 8108,
        "source_type": "youtube",
        "source_id": "yt-valid-egypt-nt",
        "canonical_url": "https://www.youtube.com/watch?v=yt-valid-egypt-nt",
        "source_name": "أون تايم سبورتس",
        "category": "youtube",
        "title": "مواعيد مباريات منتخب مصر المقبلة",
        "summary_generated": "",
        "chunks": [good_text],
        "_timed_chunks": [(good_text, 15000, 32000)],
        "published_at": pub,
        "score": 0.87,
        "transcript_provenance": "youtube_auto_caption",
        "transcript_language": "ar",
        "evidence_start_ms": 15000,
        "evidence_end_ms": 32000,
    }


class EgyptianSportsRelevanceTests(unittest.TestCase):
    # Mandatory Test 1: Egyptian sports query + Egyptian club article -> accepted
    def test_01_egyptian_club_articles_accepted(self):
        self.assertTrue(_item_matches_domain(_al_ahly_article(), "sports"))
        self.assertTrue(_item_matches_domain(_zamalek_dunga_article(), "sports"))

    # Mandatory Test 2: Egyptian sports query + unrelated Atletico Madrid article -> rejected
    def test_02_unrelated_atletico_madrid_rejected(self):
        self.assertFalse(_item_matches_domain(_atletico_simeone_article(), "sports"))

    # Mandatory Test 3: Egyptian sports query + USD exchange-rate transcript -> rejected
    def test_03_usd_exchange_rate_transcript_rejected(self):
        self.assertFalse(_item_matches_domain(_usd_bank_ahly_video(), "sports"))

    # Mandatory Test 4: Egyptian sports query + gold-price / US Fed transcript -> rejected
    def test_04_gold_price_and_fed_transcript_rejected(self):
        self.assertFalse(_item_matches_domain(_gold_fed_video(), "sports"))

    # Mandatory Test 5: Morocco-Niger rejected unless explicit Egyptian connection is established
    def test_05_morocco_niger_rejected_unless_egyptian_connection(self):
        self.assertFalse(
            _item_matches_domain(_morocco_niger_video(with_egypt_link=False), "sports")
        )
        self.assertTrue(
            _item_matches_domain(_morocco_niger_video(with_egypt_link=True), "sports")
        )

    # Mandatory Test 6: Relevant but corrupted YouTube transcript rejected; valid auto-caption accepted
    def test_06_corrupted_youtube_transcript_rejected_valid_auto_caption_accepted(self):
        corrupted = _corrupted_egypt_sports_video()
        valid = _valid_egypt_sports_video()
        overview = _build_domain_overview_answer(
            [corrupted, valid],
            "sports",
            timeframe_days=7,
            now=FIXED_NOW,
        )
        self.assertIsNotNone(overview)
        source_ids = [s.get("source_id") for s in overview["sources"]]
        self.assertNotIn("yt-corrupted-ahly", source_ids)
        self.assertIn("yt-valid-egypt-nt", source_ids)
        self.assertNotIn("4نص", overview["answer"])

    # Mandatory Test 7: Exact 6-source reproduction on "طب والرياضة؟" -> ONLY the 2 valid sources cited
    def test_07_exact_repro_only_two_valid_egyptian_sports_sources_survive(self):
        six_sources = [
            _atletico_simeone_article(),
            _al_ahly_article(),
            _usd_bank_ahly_video(),
            _zamalek_dunga_article(),
            _morocco_niger_video(with_egypt_link=False),
            _gold_fed_video(),
        ]
        with patch("src.rag_engine.hybrid_retrieve", return_value=six_sources):
            result = answer_question_with_rag(
                "طب والرياضة؟",
                history=PRIOR_HISTORY,
            )
        sources = result.get("sources") or []
        cited_ids = {s.get("article_id") for s in sources}
        self.assertEqual(cited_ids, {8101, 8102})
        self.assertEqual(len(sources), 2)
        ans = result.get("answer") or ""
        self.assertIn("الأهلي", ans)
        self.assertIn("الزمالك", ans)
        for forbidden in ("أتلتيكو", "سيميوني", "الدولار", "البنك الأهلي", "الذهب", "الفيدرالي", "النيجر", "المغرب"):
            self.assertNotIn(forbidden, ans)

    # Mandatory Test 8: Seven-day query with incomplete source coverage discloses limitation
    def test_08_seven_day_incomplete_coverage_discloses_limitation(self):
        # Only Dec 5 and Dec 6 are valid Egyptian sports; Dec 9 rows are irrelevant & rejected.
        mixed = [
            _atletico_simeone_article(pub="2026-12-09T11:00:00+02:00"),
            _usd_bank_ahly_video(pub="2026-12-09T10:00:00+02:00"),
            _al_ahly_article(pub="2026-12-06T12:00:00+02:00"),
            _zamalek_dunga_article(pub="2026-12-05T14:30:00+02:00"),
        ]
        overview = _build_domain_overview_answer(
            mixed,
            "sports",
            timeframe_days=7,
            now=FIXED_NOW,
        )
        self.assertIsNotNone(overview)
        # Latest date must reflect ONLY accepted sources (Dec 6), NOT rejected Dec 9 videos!
        self.assertEqual(overview["domain_overview"]["latest_date"], "2026-12-06")
        self.assertTrue(overview["domain_overview"]["partial_coverage"])
        ans = overview["answer"]
        self.assertIn("6 ديسمبر 2026", ans)
        self.assertIn("جزئية", ans)
        self.assertIn("9 ديسمبر 2026", ans)

    # Bonus 9: Explicit international sports questions are NOT over-restricted
    def test_09_explicit_international_sports_questions_still_accepted(self):
        ea_atletico = assess_evidence(
            "ما أخبار أتلتيكو مدريد وسيميوني؟",
            [_atletico_simeone_article()],
        )
        self.assertTrue(ea_atletico.sufficient)

        ea_morocco = assess_evidence(
            "ماذا قالت التقارير عن مباراة المغرب والنيجر؟",
            [_morocco_niger_video(with_egypt_link=False)],
        )
        self.assertTrue(ea_morocco.sufficient)

    # Bonus 10: YouTube metadata/title never overrides unrelated transcript content
    def test_10_youtube_title_metadata_never_used_to_pass_sports_scope(self):
        disguised_video = dict(_usd_bank_ahly_video())
        disguised_video["title"] = "أخبار الأهلي والزمالك في الدوري المصري اليوم"
        self.assertFalse(_item_matches_domain(disguised_video, "sports"))

    # Bonus 11: When ONLY irrelevant sources exist for Egyptian sports, no padding/fabrication and no premature discovery
    def test_11_all_irrelevant_sources_yield_honest_insufficiency_without_pre_approval_discovery(self):
        only_bad = [
            _atletico_simeone_article(),
            _usd_bank_ahly_video(),
            _gold_fed_video(),
            _morocco_niger_video(with_egypt_link=False),
        ]
        with patch("src.rag_engine.hybrid_retrieve", return_value=only_bad), \
             patch("src.youtube_on_demand_discovery.discover_and_acquire") as mock_yt_disc, \
             patch("src.newspaper_on_demand_discovery.discover_and_acquire_newspapers") as mock_np_disc:
            result = answer_question_with_rag(
                "طب والرياضة؟",
                history=PRIOR_HISTORY,
            )
        self.assertFalse(mock_yt_disc.called, "Must not run YouTube discovery before approval")
        self.assertFalse(mock_np_disc.called, "Must not run newspaper discovery before approval")
        self.assertEqual(result.get("sources") or [], [])
        self.assertNotIn("أتلتيكو", result.get("answer") or "")
        self.assertNotIn("الدولار", result.get("answer") or "")
        self.assertNotIn("الذهب", result.get("answer") or "")

    # Bonus 12: Out-of-window articles (>7 days old) are excluded from a 7-day overview
    def test_12_out_of_window_articles_excluded_from_seven_day_overview(self):
        old_ahly = _al_ahly_article(pub="2026-11-15T12:00:00+02:00")
        old_ahly["article_id"] = 8199
        recent_zamalek = _zamalek_dunga_article(pub="2026-12-06T14:30:00+02:00")
        overview = _build_domain_overview_answer(
            [old_ahly, recent_zamalek],
            "sports",
            timeframe_days=7,
            now=FIXED_NOW,
        )
        self.assertIsNotNone(overview)
        self.assertEqual([s["article_id"] for s in overview["sources"]], [8102])

    # Mandatory Test 13 (Phase 3 #10): Correct category ("حوادث") but wrong location (Helwan vs Warraq) -> rejected
    def test_13_correct_category_wrong_location_rejected(self):
        wrong_loc = {
            "article_id": 8120,
            "source_type": "newspaper",
            "source_id": "https://example.invalid/helwan-fire",
            "canonical_url": "https://example.invalid/helwan-fire",
            "source_name": "اليوم السابع",
            "category": "حوادث",
            "title": "اندلاع حريق هائل في مخزن بمنطقة حلوان والسيطرة عليه",
            "summary_generated": "تمكنت قوات الحماية المدنية من السيطرة على حريق هائل اندلع داخل مخزن بمنطقة حلوان.",
            "chunks": ["تمكنت قوات الحماية المدنية من السيطرة على حريق هائل اندلع داخل مخزن بمنطقة حلوان."],
            "published_at": "2026-12-08T10:00:00+02:00",
            "score": 0.91,
        }
        ea = assess_evidence("هل توجد أخبار عن حوادث أو حرائق في الوراق؟", [wrong_loc])
        self.assertFalse(ea.sufficient)
        self.assertEqual(ea.usable_items, [])

    # Mandatory Test 14 (Phase 3 #11): Matching keywords ("المنيا", "طقس") but wrong event (rain/fire vs tornado) -> rejected
    def test_14_matching_keywords_wrong_event_rejected(self):
        wrong_event = {
            "article_id": 8121,
            "source_type": "newspaper",
            "source_id": "https://example.invalid/minya-rain",
            "canonical_url": "https://example.invalid/minya-rain",
            "source_name": "القاهرة 24",
            "category": "حوادث",
            "title": "طقس معتدل وأمطار خفيفة في محافظة المنيا اليوم",
            "summary_generated": "شهدت محافظة المنيا اليوم طقسا معتدلا مع سقوط أمطار خفيفة دون وقوع خسائر.",
            "chunks": ["شهدت محافظة المنيا اليوم طقسا معتدلا مع سقوط أمطار خفيفة دون وقوع خسائر."],
            "published_at": "2026-12-09T09:00:00+02:00",
            "score": 0.88,
        }
        ea = assess_evidence("هل حدث إعصار في محافظة المنيا؟", [wrong_event])
        self.assertFalse(ea.sufficient)
        self.assertEqual(ea.usable_items, [])

    def test_15_chunk_header_outlet_and_impact_metadata_do_not_bypass_egyptian_scope(self):
        foreign_with_header = _atletico_simeone_article()
        foreign_with_header["chunks"] = [
            "[المصدر: القاهرة 24 | القسم: رياضة | التاريخ: 2026-12-07 | الكيانات: أتلتيكو مدريد]\n"
            "العنوان: سيميوني بعد الخسارة أمام بيتيس: المباراة لم تكن ممتعة بالنسبة لنا\n"
            "الملخص: أكد دييجو سيميوني أن المباراة التي أقيمت الساعة 10 بتوقيت القاهرة لم تكن ممتعة.\n"
            "الأثر على مصر: محايد (منخفض - خارجي) — لا يوجد تأثير مباشر على مصر."
        ]
        self.assertFalse(_item_matches_domain(foreign_with_header, "sports"))

    def test_16_club_prefix_nadi_not_required_literally(self):
        ahly_without_nadi = {
            "article_id": 8130,
            "source_type": "newspaper",
            "source_id": "https://example.invalid/ahly-no-nadi",
            "canonical_url": "https://example.invalid/ahly-no-nadi",
            "source_name": "اليوم السابع",
            "category": "رياضة",
            "title": "بعثة الأهلي تعود إلى القاهرة عقب مواجهة أسكو دي كارا في الكونفدرالية",
            "summary_generated": "عادت بعثة الأهلي إلى القاهرة عقب خوض مواجهة أسكو دي كارا في بطولة الكونفدرالية الإفريقية.",
            "chunks": ["عادت بعثة الأهلي إلى القاهرة عقب خوض مواجهة أسكو دي كارا في بطولة الكونفدرالية الإفريقية."],
            "published_at": "2026-12-06T11:05:00+02:00",
            "score": 0.90,
        }
        ea = assess_evidence("ما آخر أخبار النادي الأهلي؟", [ahly_without_nadi])
        self.assertTrue(ea.sufficient)
        self.assertEqual(len(ea.usable_items), 1)

    def test_17_location_verification_clause_does_not_filter_subject(self):
        from src.location_reference import location_verification_governorates

        q_verify = "ما تفاصيل المتحف المصري الكبير؟ وهل يقع في أسوان؟"
        self.assertEqual(location_verification_governorates(q_verify), {"أسوان"})
        gem_giza = {
            "article_id": 8131,
            "source_type": "newspaper",
            "source_id": "https://example.invalid/gem-giza",
            "canonical_url": "https://example.invalid/gem-giza",
            "source_name": "بي بي سي",
            "category": "أخرى",
            "title": "المتحف المصري الكبير: عرض صور للمراسم المهيبة التي صاحبت افتتاح المتحف",
            "summary_generated": "افتتحت مصر المتحف المصري الكبير في الجيزة بالقرب من أهرامات الجيزة، ويضم أكثر من 100 ألف قطعة أثرية.",
            "chunks": ["افتتحت مصر المتحف المصري الكبير في الجيزة بالقرب من أهرامات الجيزة، ويضم أكثر من 100 ألف قطعة أثرية."],
            "published_at": "2026-11-02T02:29:00+02:00",
            "score": 0.89,
        }
        ea_verify = assess_evidence(q_verify, [gem_giza])
        self.assertTrue(ea_verify.sufficient)
        # Assertive location constraint without "هل يقع في" STILL rejects Giza:
        q_assertive = "ما تفاصيل حفل افتتاح المتحف المصري الكبير في أسوان عام 2026؟"
        self.assertEqual(location_verification_governorates(q_assertive), set())
        self.assertFalse(assess_evidence(q_assertive, [gem_giza]).sufficient)

    def test_18_past_window_gold_price_satisfied_without_today_missing_warning(self):
        from datetime import date
        from src.rag_engine import _build_gold_price_answer

        past_row = {
            "article_id": 8132,
            "source_type": "newspaper",
            "source_id": "https://example.invalid/gold-dec3",
            "canonical_url": "https://example.invalid/gold-dec3",
            "source_name": "القاهرة 24",
            "category": "اقتصاد",
            "title": "سعر الذهب اليوم الخميس 3 ديسمبر 2026 في الصاغة.. عيار 21 يسجل 5765 جنيها",
            "summary_generated": "سجل سعر الذهب عيار 21 اليوم الخميس 3 ديسمبر 2026 نحو 5765 جنيها للجرام في الصاغة المصرية.",
            "chunks": ["سجل سعر الذهب عيار 21 اليوم الخميس 3 ديسمبر 2026 نحو 5765 جنيها للجرام في الصاغة المصرية."],
            "published_at": "2026-12-03T12:00:00+02:00",
            "score": 0.92,
        }
        res = _build_gold_price_answer(
            [past_row],
            requested_window_label="الأسبوع الماضي",
            requested_date_to=date(2026, 12, 4),
            now=FIXED_NOW,
        )
        self.assertIsNotNone(res)
        self.assertTrue(res["gold_price"]["is_window_satisfied"])
        self.assertNotIn("لا يتوفر في الأرشيف سعر جديد موثق لتاريخ اليوم", res["answer"])
        self.assertIn("5,765", res["answer"])


if __name__ == "__main__":
    unittest.main()
