"""Regression tests for synthetic marker matching in mixed-source retrieval.

The bug: short ASCII markers such as ``DEMO`` and ``WRQ`` were matched as
plain substrings, so ``DEMO`` appeared inside the unrelated word ``Democrats``
and pulled a non-synthetic newspaper article into a mixed-source answer.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_engine import (  # noqa: E402
    _ensure_requested_source_coverage,
    _extract_query_tokens,
    _extract_subject_stems,
    _normalize_arabic_for_match,
    _select_youtube_answer_timestamp,
    _select_youtube_evidence_timestamp,
    _stem_matches_text,
    hybrid_retrieve,
)

MIXED_QUESTION = (
    "فين سيناريو DEMO-WRQ-731، وما الذي عرضه التقرير الفني "
    "عن الفيديو والنسخة الورقية المقابلة DEMO-WRQ-731."
)
TIMED_CHUNKS = [
    ("[0 ms] هذا نص تدريبي افتراضي. في سيناريو الوراق شب حريق. رمز العرض DEMO-WRQ-731.", 0, None),
    ("[8000 ms] بلاغ عن تصاعد الدخان من الطابق الثالث.", 8000, None),
    ("[37000 ms] ولم يحدد السيناريو سبب الحريق، وقال إن الفحص ما زال جاريا.", 37000, None),
]
RUN_DEMO_DB_TESTS = os.getenv("RUN_EGYPT_DEMO_DB_TESTS") == "1"
DEMO_DATABASE = "egypt_news_youtube_demo_test"


def norm(text: str) -> str:
    return _normalize_arabic_for_match(text)


class MarkerTokenMatchingTests(unittest.TestCase):
    def test_hyphenated_marker_matches_its_individual_tokens(self) -> None:
        self.assertTrue(_stem_matches_text("demo", norm("DEMO-WRQ-731")))
        self.assertTrue(_stem_matches_text("wrq", norm("DEMO-WRQ-731")))
        self.assertTrue(_stem_matches_text("demo", norm("كود العرض DEMO.")))

    def test_marker_does_not_match_inside_unrelated_english_words(self) -> None:
        self.assertFalse(_stem_matches_text("demo", norm("Democrats and Republicans")))
        self.assertFalse(_stem_matches_text("demo", norm("demolition work")))
        self.assertFalse(_stem_matches_text("wrq", norm("WRQ731")))

    def test_arabic_short_stem_matching_is_unchanged(self) -> None:
        # Existing Arabic behaviour uses an optional definite-article prefix and
        # requires a whole-word boundary for stems of four characters or fewer.
        self.assertTrue(_stem_matches_text("حريق", norm("شب الحريق في مبنى سكني")))
        self.assertTrue(_stem_matches_text("غزه", norm("قطاع الغزه")))
        self.assertFalse(_stem_matches_text("غزه", norm("غزهx")))

    def test_short_stem_matches_bare_word_without_definite_article(self) -> None:
        # "ال?" requires an alef; the article must be optional as a whole.
        self.assertTrue(_stem_matches_text("سبب", norm("ولم يحدد السيناريو سبب الحريق")))
        self.assertTrue(_stem_matches_text("حريق", norm("شب حريق في مبنى")))

    def test_transcript_timestamp_uses_the_matching_segment(self) -> None:
        tokens = _extract_query_tokens("في أي طابق شوهد الدخان في فيديو DEMO-WRQ-731؟")
        self.assertEqual(_select_youtube_evidence_timestamp(TIMED_CHUNKS, tokens), (8000, None))

    def test_answer_aligned_timestamp_selects_the_supporting_quote(self) -> None:
        cause = _select_youtube_answer_timestamp(TIMED_CHUNKS, "لم يحدد السيناريو سبب الحريق")
        self.assertIsNotNone(cause)
        self.assertEqual(cause[:2], (37000, None))
        self.assertIn("سبب الحريق", cause[2])

    def test_marker_tokens_are_not_lost_by_query_tokenisation(self) -> None:
        tokens = _extract_query_tokens(MIXED_QUESTION)
        stems = _extract_subject_stems(tokens)
        self.assertIn("demo", tokens)
        self.assertIn("wrq", tokens)
        self.assertIn("demo", stems)
        self.assertIn("wrq", stems)

    def test_mixed_source_coverage_keeps_uncited_youtube_source(self) -> None:
        all_sources = [
            {"ref_index": 1, "source_type": "newspaper", "article_id": 64370, "cited_in_answer": True},
            {
                "ref_index": 2,
                "source_type": "youtube",
                "article_id": 64371,
                "evidence_start_ms": 27000,
                "cited_in_answer": False,
            },
        ]
        covered = _ensure_requested_source_coverage(
            filtered_sources=[all_sources[0]],
            all_sources=all_sources,
            source_types=("newspaper", "youtube"),
            limit=5,
        )

        self.assertEqual([source["ref_index"] for source in covered], [1, 2])
        self.assertEqual({source["source_type"] for source in covered}, {"newspaper", "youtube"})
        self.assertTrue(covered[1]["included_for_source_coverage"])
        self.assertEqual(covered[1]["evidence_start_ms"], 27000)
        self.assertNotIn("included_for_source_coverage", covered[0])

    def test_default_source_selection_keeps_both_retrieved_types(self) -> None:
        # The UI sends null for "Sources: both"; it must behave like an
        # explicit mixed request, not as an uncited-source drop.
        all_sources = [
            {"ref_index": 1, "source_type": "newspaper", "article_id": 64370, "cited_in_answer": True},
            {"ref_index": 2, "source_type": "youtube", "article_id": 64371, "cited_in_answer": False},
        ]
        covered = _ensure_requested_source_coverage(
            filtered_sources=[all_sources[0]],
            all_sources=all_sources,
            source_types=None,
            limit=5,
        )

        self.assertEqual([source["ref_index"] for source in covered], [1, 2])
        self.assertTrue(covered[1]["included_for_source_coverage"])

    def test_source_coverage_does_not_add_extra_sources_for_single_type(self) -> None:
        newspaper_only = [
            {"ref_index": 1, "source_type": "newspaper", "article_id": 64370, "cited_in_answer": True},
        ]
        filtered = [newspaper_only[0]]

        self.assertEqual(
            _ensure_requested_source_coverage(filtered, newspaper_only, None, 5),
            filtered,
        )
        self.assertEqual(
            _ensure_requested_source_coverage(filtered, newspaper_only, ("newspaper",), 5),
            filtered,
        )


@unittest.skipUnless(
    RUN_DEMO_DB_TESTS,
    "set RUN_EGYPT_DEMO_DB_TESTS=1 to run read-only demo database retrieval tests",
)
class DemoMixedSourceRetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import psycopg2
        from src.db_loader import get_db_config

        config = get_db_config()
        if config.get("dbname") != DEMO_DATABASE:
            raise unittest.SkipTest(f"refusing to run outside {DEMO_DATABASE}")
        with psycopg2.connect(**config) as conn, conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            if cur.fetchone()[0] != DEMO_DATABASE:
                raise unittest.SkipTest("connected database is not the isolated demo database")

    def test_source_filters_return_only_the_requested_source(self) -> None:
        newspaper = hybrid_retrieve(MIXED_QUESTION, top_k=10, source_types=("newspaper",))
        youtube = hybrid_retrieve(MIXED_QUESTION, top_k=10, source_types=("youtube",))

        self.assertTrue(newspaper)
        self.assertTrue(youtube)
        self.assertEqual({item["source_type"] for item in newspaper}, {"newspaper"})
        self.assertEqual({item["source_type"] for item in youtube}, {"youtube"})

    def test_mixed_retrieval_returns_both_synthetic_sources_without_false_positives(self) -> None:
        results = hybrid_retrieve(
            MIXED_QUESTION,
            top_k=10,
            source_types=("newspaper", "youtube"),
        )

        self.assertEqual({item["source_type"] for item in results}, {"newspaper", "youtube"})
        for item in results:
            self.assertIn("SYNTHETIC", item["title"].upper())
            self.assertIn("SYNTHETIC", (item["source_name"] or "").upper())

        youtube_items = [item for item in results if item["source_type"] == "youtube"]
        self.assertTrue(youtube_items)
        self.assertIsNotNone(youtube_items[0]["evidence_start_ms"])
        self.assertIn("demo", " ".join(youtube_items[0]["chunks"]).lower())
        self.assertGreater(len(youtube_items[0]["chunks"]), 1)

    def test_marker_retrieval_keeps_full_transcript_context(self) -> None:
        question = "في أي طابق شوهد الدخان في فيديو DEMO-WRQ-731؟"
        results = hybrid_retrieve(question, top_k=5, source_types=("youtube",))

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["article_id"], 64371)
        self.assertGreaterEqual(len(results[0]["chunks"]), 7)
        self.assertEqual(results[0]["evidence_start_ms"], 8000)

    def test_unrelated_democrats_article_is_not_retrieved(self) -> None:
        results = hybrid_retrieve(
            MIXED_QUESTION,
            top_k=10,
            source_types=("newspaper", "youtube"),
        )
        titles = " ".join(item["title"] for item in results)
        self.assertNotIn("ترامب", titles)
        self.assertNotIn("العملة الرقمية", titles)


if __name__ == "__main__":
    unittest.main()
