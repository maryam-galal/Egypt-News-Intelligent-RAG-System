"""Unseen-holdout metamorphic generalization tests and zero-hardcoding static audit.

Every test in this file deliberately avoids the original debugging examples
(Warraq, Gold, Okra, Asyut, Essam El-Hadary, Amr Adib, Alexandria/Cairo) and
exercises brand-new governorates, commodities, public figures, clickbait styles,
and multi-turn conversation chains to prove the fixes are structurally general.
"""
from __future__ import annotations

import pathlib
import unittest
from unittest.mock import patch

from src.arabic_query import detect_and_convert_english_keyboard_arabic
from src.query_router import resolve_conversational_followup, route_query
from src.rag_engine import (
    FORMAL_INVALID_REPLY,
    _extract_query_tokens,
    _extract_subject_stems,
    _select_numeric_text_evidence,
    answer_question_with_rag,
)
from src.rag_evidence_assessment import (
    assess_evidence,
    extract_question_terms,
    is_sensational_tabloid_youtube_text,
    youtube_clickbait_risk_score,
)
from src.youtube_on_demand_config import OnDemandDiscoveryConfig
from src.youtube_on_demand_discovery import VideoCandidate, rank_candidates


SRC_DIR = pathlib.Path(__file__).resolve().parent.parent / "src"


class GeneralizationHoldoutTests(unittest.TestCase):
    # 1. Static zero-hardcoding audit across src/
    def test_01_zero_debug_hardcoding_in_src(self):
        forbidden_literals = (
            "FQnxLCvufGQ",
            "c8GaP4k9Gbw",
            "LNv1hwQ_zFY",
            "4OpskSSPf_g",
            "nzMjBCLoXPE",
            "عصام الحضري",
            "عمرو أديب",
            "عمرو اديب",
            "مجدى القبلاوى",
            "الباميه",
            "البامية",
        )
        violations: list[str] = []
        for py_file in sorted(SRC_DIR.glob("*.py")):
            text = py_file.read_text(encoding="utf-8", errors="ignore")
            for literal in forbidden_literals:
                if literal in text:
                    violations.append(f"{py_file.name}: contains {literal!r}")
        self.assertEqual(violations, [], f"Hardcoded debug literals found in src/: {violations}")

    # 2. Metamorphic dialect, typo & filler invariance on unseen queries
    def test_02_metamorphic_dialect_and_typo_invariance(self):
        # Unseen query 1: iron prices in Damietta across MSA, colloquial, typos
        msa = extract_question_terms("ما أسعار الحديد في دمياط؟")
        colloquial = extract_question_terms("طب يعني ممكن تقولي اسعار الحديد في دمياط ايه؟")
        typos = extract_question_terms("طيب عايز اسعار الحديد فى دمياط")
        self.assertEqual(msa.subject_terms, colloquial.subject_terms)
        self.assertEqual(msa.subject_terms, typos.subject_terms)
        self.assertEqual(msa.location_terms, colloquial.location_terms)
        self.assertIn("دمياط", msa.location_terms)
        self.assertIn("حديد", msa.subject_terms)

        # Unseen query 2: English-keyboard layout conversion on unseen topics
        self.assertEqual(detect_and_convert_english_keyboard_arabic("hofhv hg],ghv"), "اخبار الدولار")
        self.assertEqual(detect_and_convert_english_keyboard_arabic("hofhv hghrwv"), "اخبار الاقصر")
        # Real English queries stay English
        self.assertEqual(
            detect_and_convert_english_keyboard_arabic("Latest Suez Canal revenue news"),
            "Latest Suez Canal revenue news",
        )

    # 3. Structural person-name proximity rule for unseen public figures with unlisted professions
    def test_03_unseen_who_is_person_proximity_without_fixed_job_title(self):
        # Professions like "سباحة", "آثار", "طيار" are NOT required in any fixed job-title list
        unseen_cases = (
            (
                "من هي فريدة عثمان؟",
                "تألق فريدة عثمان في بطولة العالم",
                "حققت فريدة عثمان ميدالية برونزية جديدة في سباق الفراشة خلال منافسات بطولة العالم المائية هذا الموسم.",
            ),
            (
                "من هو سليم حسن؟",
                "إحياء ذكرى سليم حسن في القاهرة",
                "نظمت دار الأوبرا ندوة ثقافية حول مؤلفات سليم حسن وموسوعته الشهيرة عن الحضارة الفرعونية القديمة.",
            ),
            (
                "من هو مجدي يعقوب؟",
                "مؤسسة مجدي يعقوب تتوسع في أسوان",
                "أعلنت مؤسسة مجدي يعقوب للقلب عن افتتاح جناح جديد لاستقبال الأطفال وإجراء الجراحات الدقيقة بالمجان.",
            ),
        )
        for q, title, chunk in unseen_cases:
            item = {"source_type": "newspaper", "article_id": 101, "title": title, "chunks": [chunk]}
            ea = assess_evidence(q, [item])
            self.assertTrue(ea.sufficient, f"Expected proximity rule to accept {q}, got {ea.reason}")

        # Negative: scattered coincidental mentions of "سليم" and "حسن" far apart must NOT pass
        scattered = {
            "source_type": "newspaper",
            "article_id": 102,
            "title": "تطورات اقتصادية وزراعية في المحافظات",
            "chunks": [
                "أكدت التقارير أن الطريق سليم تماما بعد أعمال الصيانة التي امتدت لثلاثة أسابيع متواصلة عبر عدة مراكز "
                "ومدن ساحلية، كما أضاف التقرير في ختامه أن الأداء العام حسن مقارنة بالفترة نفسها من العام الماضي."
            ],
        }
        ea_scattered = assess_evidence("من هو سليم حسن؟", [scattered])
        self.assertFalse(ea_scattered.sufficient, "Scattered non-adjacent name words must not pass")

    # 4. Structural YouTube clickbait scoring catches unseen phrasing with zero hardcoded phrases
    def test_04_unseen_structural_clickbait_scoring_and_ranking(self):
        # Brand-new unseen tabloid title (uses structural signals: shock hook + tatweel obfuscation + emoji storm + viral tag)
        unseen_tabloid_title = "لن تصدق ما حدث!! فضيحة القـ ـتل هزت الجميع 😱🔥😭 #اكسبلور"
        self.assertGreaterEqual(youtube_clickbait_risk_score(title=unseen_tabloid_title), 0.65)
        self.assertTrue(is_sensational_tabloid_youtube_text(title=unseen_tabloid_title))

        # Genuine news title with 1 emoji stays clean
        genuine_news_title = "عاجل: ارتفاع أسعار الأسمنت والحديد اليوم في الأسواق المصرية 🔥"
        self.assertLess(youtube_clickbait_risk_score(title=genuine_news_title), 0.25)
        self.assertFalse(is_sensational_tabloid_youtube_text(title=genuine_news_title))

        # Borderline clickbait from unverified channel gets demoted below clean news in rank_candidates
        borderline = VideoCandidate(
            video_id="border1",
            title="أسعار الأسمنت في مصر!! صدمة في السوق 😱🔥😭 #اكسبلور",
            channel_title="منوعات عشوائية",
            published_at="2026-12-08T10:00:00Z",
        )
        clean_news = VideoCandidate(
            video_id="clean1",
            title="أسعار الأسمنت والحديد اليوم في مصر - تقرير اقتصادي",
            channel_title="قناة النيل للأخبار",
            published_at="2026-12-08T10:00:00Z",
        )
        with patch("src.youtube_on_demand_discovery._channel_reliability", return_value={"": 0.5}):
            ranked = rank_candidates(
                "ما أسعار الأسمنت في مصر؟",
                [borderline, clean_news],
                config=OnDemandDiscoveryConfig(),
            )
        self.assertEqual(ranked[0].video_id, "clean1")
        self.assertGreater(ranked[0].final_score, ranked[1].final_score)

    # 5. Unseen short-stem & institutional location isolation (Qena vs Suez Canal, Port Said vs Bank of Suez)
    def test_05_unseen_location_and_bank_isolation(self):
        bank_suez = {
            "source_type": "newspaper",
            "article_id": 201,
            "title": "أسعار العملات الأجنبية في البنوك المصرية اليوم",
            "chunks": ["استقر سعر اليورو في بنك السويس وبنك القاهرة وبنك مصر عند مستويات متقاربة."],
        }
        real_suez = {
            "source_type": "newspaper",
            "article_id": 202,
            "title": "ميناء السويس يستقبل سفينة بضائع جديدة",
            "chunks": ["استقبلت محافظة السويس اليوم سفينة تجارية محملة بسلع استراتيجية في ميناء السويس."],
        }
        ea_suez = assess_evidence("ما آخر أخبار السويس؟", [bank_suez, real_suez])
        self.assertTrue(ea_suez.sufficient)
        self.assertEqual([i["article_id"] for i in ea_suez.usable_items], [202])

        # Qena ("قنا") must never match "قناة"
        canal_article = {
            "source_type": "newspaper",
            "article_id": 203,
            "title": "ارتفاع إيرادات قناة السويس خلال الربع الأخير",
            "chunks": ["سجلت هيئة قناة السويس زيادة ملحوظة في حركة عبور السفن."],
        }
        qena_article = {
            "source_type": "newspaper",
            "article_id": 204,
            "title": "افتتاح وحدة صحية جديدة في محافظة قنا",
            "chunks": ["افتتح محافظ قنا اليوم وحدة صحية مطورة لخدمة أهالي المركز."],
        }
        ea_qena = assess_evidence("ما آخر أخبار محافظة قنا؟", [canal_article, qena_article])
        self.assertTrue(ea_qena.sufficient)
        self.assertEqual([i["article_id"] for i in ea_qena.usable_items], [204])

    # 6. Unseen subject-first numeric quote selection (building materials: steel vs cement vs gypsum)
    def test_06_unseen_subject_first_numeric_quote_selection(self):
        item = {
            "source_type": "newspaper",
            "title": "أسعار مواد البناء اليوم.. الأسمنت يسجل 2850 جنيها والجبس 1400 جنيها",
            "summary_generated": "شهدت أسعار الحديد استقرارا بين 38000 و39500 و40200 و41000 جنيها للطن في المصانع.",
            "chunks": [
                "شهدت أسعار الحديد استقرارا بين 38000 و39500 و40200 و41000 جنيها للطن في المصانع."
            ],
        }
        q_cement, _, _ = _select_numeric_text_evidence(item, _extract_query_tokens("سعر الاسمنت"))
        self.assertIn("الأسمنت", q_cement)
        self.assertIn("2850", q_cement)

        q_gypsum, _, _ = _select_numeric_text_evidence(item, _extract_query_tokens("اسعار الجبس"))
        self.assertIn("الجبس", q_gypsum)
        self.assertIn("1400", q_gypsum)

    # 7. Unseen multi-turn follow-up chains (Dakahlia collapse, Aswan vs Luxor, Politics -> Health -> Education)
    def test_07_unseen_multiturn_followup_chains_and_switches(self):
        # Chain A: Dakahlia bridge collapse -> causes -> injured count -> Matrouh switch
        h_dak = [{"role": "user", "content": "هل توجد أخبار عن انهيار كوبري في الدقهلية؟"}]
        r1, u1 = resolve_conversational_followup("وما أسباب الانهيار؟", h_dak)
        self.assertTrue(u1)
        self.assertIn("الدقهلية", r1)

        h_dak2 = h_dak + [{"role": "user", "content": "وما أسباب الانهيار؟"}]
        r2, u2 = resolve_conversational_followup("وكم عدد المصابين؟", h_dak2)
        self.assertTrue(u2)
        self.assertIn("الدقهلية", r2)

        r3, u3 = resolve_conversational_followup("وما آخر أخبار السياحة في مطروح؟", h_dak2)
        self.assertFalse(u3, "Switch to Matrouh must not inherit Dakahlia")
        self.assertNotIn("الدقهلية", r3)

        # Chain B: Aswan vs Luxor comparison
        h_upper = [
            {"role": "user", "content": "ما آخر أخبار أسوان؟"},
            {"role": "user", "content": "وماذا عن الأقصر؟"},
        ]
        r_comp, u_comp = resolve_conversational_followup("قارن بينهما", h_upper)
        self.assertTrue(u_comp)
        self.assertIn("أسوان", r_comp)
        self.assertIn("الأقصر", r_comp)

        # Chain C: Domain-only switches (Politics -> Health -> Society/Education -> Economy)
        h_pol = [{"role": "user", "content": "ما هي الأوضاع السياسية في مصر؟"}]
        for fq, expected_dom in (
            ("والصحة؟", "health"),
            ("طب والتعليم؟", "society"),
            ("وماذا عن الاقتصاد؟", "economy"),
        ):
            res_q, used = resolve_conversational_followup(fq, h_pol)
            self.assertTrue(used)
            routed = route_query(res_q, history=h_pol, allow_llm_fallback=False)
            self.assertEqual(routed.domain, expected_dom)
            self.assertTrue(routed.broad_domain)

    # 8. Unseen Arabic words never corrupted by commodity synonym substrings
    def test_08_unseen_words_immune_to_synonym_substring_corruption(self):
        unseen_words = {
            "الأكاديمية": "اكاديميه",
            "الإعلامية": "اعلاميه",
            "البرلمانية": "برلمانيه",
            "التعليمية": "تعليميه",
            "المرزوقي": "مرزوقي",
            "الضغوط": "ضغوط",
            "التطرق": "تطرق",
            "التلاحم": "تلاحم",
            "وزير": "وزير",
            "فرنسا": "فرنسا",
        }
        for raw, expected_stem in unseen_words.items():
            stems = _extract_subject_stems({raw})
            self.assertEqual(stems, [expected_stem], f"Word {raw!r} was corrupted to {stems}")


if __name__ == "__main__":
    unittest.main()
