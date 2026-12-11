"""Regressions for preserving transcript negation and timestamped evidence."""
import unittest

from src.rag_engine import (
    _answer_inverts_negated_transcript,
    _build_partial_evidence_fallback,
    _claim_stance,
    _clean_youtube_context_text,
    _direct_negated_claim,
)

CLAIMS = ("وقف", "اطلاق", "نار")


def negated_video() -> dict:
    return {
        "article_id": 501,
        "source_type": "youtube",
        "source_id": "negated-video",
        "title": "عنوان وصفي فقط",
        "summary_generated": "ملخص وصفي فقط",
        "source_name": "قناة الاختبار",
        "category": "يوتيوب",
        "governorate": None,
        "published_at": "2026-11-29T10:00:00+00:00",
        "canonical_url": "https://www.youtube.com/watch?v=negated-video",
        "score": 1.0,
        "chunks": [
            "وقف حقيقي لاطلاق النار في قطاع غزة الموت",
            "لا نستطيع الحديث عن ان هناك",
            "مستمر حتى هذه اللحظة منذ وقف اطلاق النار",
        ],
        "evidence_start_ms": 97000,
        "evidence_end_ms": 103400,
        "_timed_chunks": [
            ("وقف حقيقي لاطلاق النار في قطاع غزة الموت", 97000, 103400),
            ("لا نستطيع الحديث عن ان هناك", 94000, 99900),
            ("مستمر حتى هذه اللحظة منذ وقف اطلاق النار", 99900, 107900),
        ],
    }


class YoutubeNegationGuardTests(unittest.TestCase):
    def test_context_is_chronological_and_keeps_negation_before_claim(self):
        text = _clean_youtube_context_text(negated_video())
        self.assertLess(text.index("لا نستطيع"), text.index("وقف حقيقي"))
        self.assertTrue(_direct_negated_claim(text, ("وقف",)))

    def test_continuation_phrase_is_not_treated_as_negation(self):
        positive, negative = _claim_stance(
            "لا يزال وقف إطلاق النار قائما حتى الآن.",
            ("وقف",),
        )
        self.assertTrue(positive)
        self.assertFalse(negative)

    def test_positive_answer_is_rejected_when_transcript_negates_claim(self):
        self.assertTrue(
            _answer_inverts_negated_transcript(
                "استمر وقف إطلاق النار في غزة حتى الآن.",
                [negated_video()],
                CLAIMS,
            )
        )
        self.assertFalse(
            _answer_inverts_negated_transcript(
                "لا يوجد وقف حقيقي لإطلاق النار في غزة.",
                [negated_video()],
                CLAIMS,
            )
        )

    def test_partial_fallback_quotes_negation_with_its_timestamp(self):
        fallback = _build_partial_evidence_fallback(
            "ما حقيقة وقف إطلاق النار في غزة؟",
            [negated_video()],
            1,
            claim_terms=CLAIMS,
        )
        self.assertIsNotNone(fallback)
        self.assertIn("لا نستطيع", fallback["answer"])
        source = fallback["sources"][0]
        self.assertLessEqual(source["evidence_start_ms"], 97000)
        self.assertIn("&t=", source["timestamp_url"])
        self.assertNotIn("عنوان وصفي فقط", source["supporting_quote"])


if __name__ == "__main__":
    unittest.main()
