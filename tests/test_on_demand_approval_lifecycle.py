"""Regression tests for the on-demand approval lifecycle.

These cover the failures seen in live reproduction: a specific transfer claim
being widened into a generic sports overview, an approved overview reusing the
pre-approval answer without running discovery, and completion payloads that
could expose a pending approval again.
"""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from src.arabic_query import is_broad_domain_request
from src.date_window import parse_date_window
from src.query_router import RoutedQuery, route_query_fast_path
from src.rag_engine import _execute_answer_question_with_rag_unchecked
from src.youtube_on_demand_config import OnDemandDiscoveryConfig


SPORTS_TRANSFER_QUESTION = (
    "ما آخر تطورات صفقة انتقال لاعب مصري جديد إلى الدوري الياباني اليوم؟"
)
MINYA_TORNADO_QUESTION = "هل ضرب إعصار مدينة المنيا اليوم؟"


def _sports_row() -> dict:
    return {
        "source_type": "youtube",
        "source_id": "vid-sports-new",
        "article_id": None,
        "title": "الأهلي يتعاقد مع مدرب جديد",
        "summary_generated": "",
        "chunks": [
            "أعلن النادي الأهلي تعاقده مع مدرب جديد لقيادة الفريق في الدوري المصري."
        ],
        "_timed_chunks": [
            (
                "أعلن النادي الأهلي تعاقده مع مدرب جديد لقيادة الفريق في الدوري المصري.",
                1000,
                9000,
            )
        ],
        "canonical_url": "https://www.youtube.com/watch?v=vid-sports-new",
        # The approved-overview path intentionally applies a real rolling date
        # window. A hard-coded calendar date makes this regression start failing
        # as soon as that date falls outside "last 24 hours"; keep the fixture a
        # genuinely fresh video so the test exercises the second-pass overview
        # rather than the expiry of its own data.
        "published_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
        "source_name": "قناة تجريبية",
        "score": 0.9,
        "transcript_provenance": "youtube_auto_caption",
    }


class SpecificityRegressionTests(unittest.TestCase):
    def test_specific_transfer_claim_is_not_a_broad_sports_overview(self):
        self.assertFalse(is_broad_domain_request(SPORTS_TRANSFER_QUESTION))
        routed = route_query_fast_path(SPORTS_TRANSFER_QUESTION)
        self.assertIsNotNone(routed)
        self.assertFalse(routed.broad_domain)
        self.assertIsNone(routed.domain)

    def test_genuine_domain_overviews_stay_broad(self):
        for question in (
            "أحوال مصر الرياضية",
            "ما آخر تطورات الرياضة في مصر؟",
            "ما أخبار قطاع الصحة والمستشفيات؟",
            "وماذا عن الاقتصاد؟",
        ):
            with self.subTest(question=question):
                self.assertTrue(is_broad_domain_request(question))

    def test_concrete_team_or_competition_is_not_a_sector_overview(self):
        for question in ("أخبار الأهلي", "مباراة الأهلي اليوم", "أخبار البورصة"):
            with self.subTest(question=question):
                self.assertFalse(is_broad_domain_request(question))

    def test_disaster_premise_question_is_not_a_broad_overview(self):
        self.assertFalse(is_broad_domain_request(MINYA_TORNADO_QUESTION))


class SpecificQuestionNoDigestTests(unittest.TestCase):
    def _run_with_empty_retrieval(self, question: str, routed: RoutedQuery) -> dict:
        approval = {
            "token": "approval-token-specific-123456",
            "id": 71,
            "status": "pending",
            "expires_at": "2026-12-09T23:59:59+00:00",
            "approval_required": True,
        }
        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", return_value=[]), \
             patch("src.youtube_consent.create_approval", return_value=approval), \
             patch(
                 "src.youtube_on_demand_discovery.discover_and_acquire",
                 side_effect=AssertionError("No acquisition may run before approval"),
             ):
            return _execute_answer_question_with_rag_unchecked(
                question,
                top_k=5,
                discovery_config=OnDemandDiscoveryConfig(enabled=True),
                newspaper_discovery=False,
                date_window=parse_date_window("", preset="last_24h"),
            )

    def test_specific_transfer_question_stays_an_insufficiency_not_a_sports_digest(self):
        routed = RoutedQuery(
            intent="news_search",
            original_query=SPORTS_TRANSFER_QUESTION,
            category="رياضة",
        )
        result = self._run_with_empty_retrieval(SPORTS_TRANSFER_QUESTION, routed)

        self.assertTrue(result["insufficient_evidence"])
        self.assertTrue(result["approval_required"])
        self.assertIn("لم أجد دليلًا", result["answer"])
        self.assertNotIn("أبرز التطورات في المجال الرياضي", result["answer"])
        self.assertNotIn("كرة القدم", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_disaster_premise_is_investigated_not_assumed(self):
        routed = RoutedQuery(
            intent="news_search",
            original_query=MINYA_TORNADO_QUESTION,
            governorate="المنيا",
        )
        result = self._run_with_empty_retrieval(MINYA_TORNADO_QUESTION, routed)

        self.assertTrue(result["insufficient_evidence"])
        self.assertTrue(result["approval_required"])
        self.assertIn("لم أجد دليلًا", result["answer"])
        self.assertIn("لم تتوفر تغطية موثوقة", result["answer"])
        self.assertNotIn("ضرب إعصار مدينة المنيا اليوم", result["answer"])
        self.assertEqual(result["sources"], [])


class ApprovedOverviewDiscoveryTests(unittest.TestCase):
    def test_approved_overview_runs_discovery_and_answers_from_second_pass(self):
        question = "أحوال مصر الرياضية"
        routed = RoutedQuery(
            intent="news_search",
            original_query=question,
            category="رياضة",
            domain="sports",
            broad_domain=True,
            timeframe_days=7,
        )
        date_window = parse_date_window("", preset="last_24h")
        retrieval_calls: list[dict] = []
        discovery_calls: list[dict] = []

        def fake_retrieve(**kwargs):
            retrieval_calls.append(dict(kwargs))
            return [] if len(retrieval_calls) == 1 else [_sports_row()]

        def fake_discovery(question_arg, **kwargs):
            discovery_calls.append({"question": question_arg, **kwargs})
            return {
                "used": True,
                "enabled": True,
                "queries": ["رياضه"],
                "candidates": 1,
                "selected": [{"video_id": "vid-sports-new"}],
                "acquired": [
                    {
                        "video_id": "vid-sports-new",
                        "status": "indexed",
                        "reused": False,
                        "rag_available": True,
                    }
                ],
                "reused": [],
                "skipped": [],
                "errors": [],
                "suggestions": [],
                "evidence_after_discovery": False,
                "reason": "acquired_and_indexed",
            }

        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
             patch(
                 "src.youtube_on_demand_discovery.discover_and_acquire",
                 side_effect=fake_discovery,
             ):
            result = _execute_answer_question_with_rag_unchecked(
                question,
                top_k=5,
                source_types=("youtube",),
                discovery_config=OnDemandDiscoveryConfig(enabled=True),
                newspaper_discovery=False,
                discovery_approved=True,
                date_window=date_window,
            )

        self.assertEqual(len(discovery_calls), 1, "Approved overview must execute discovery")
        self.assertEqual(discovery_calls[0]["question"], question)
        self.assertTrue(
            discovery_calls[0]["terms"].has_specific_terms,
            "Approved discovery must use terms from the original question, not the generic 'أخبار'",
        )
        self.assertIn("رياضيه", discovery_calls[0]["terms"].entity_terms)
        self.assertEqual(len(retrieval_calls), 2, "Approved overview must re-retrieve")
        self.assertEqual(
            retrieval_calls[0]["date_from"],
            retrieval_calls[1]["date_from"],
            "Both retrieval passes must use the same lower date bound",
        )
        self.assertEqual(
            retrieval_calls[0]["date_to"],
            retrieval_calls[1]["date_to"],
            "Both retrieval passes must use the same upper date bound",
        )
        self.assertTrue(result["discovery"]["evidence_after_discovery"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertIn("أبرز التطورات في المجال الرياضي", result["answer"])
        self.assertIn("الأهلي", result["answer"])
        self.assertNotIn("لا تتوفر في الأرشيف تقارير جديدة", result["answer"])


class PreApprovalOverviewTests(unittest.TestCase):
    def test_widened_fallback_window_is_labeled_seven_days_and_never_acquires(self):
        question = "أحوال مصر الرياضية"
        routed = RoutedQuery(
            intent="news_search",
            original_query=question,
            category="رياضة",
            domain="sports",
            broad_domain=True,
            timeframe_days=1,
        )
        retrieval_calls: list[dict] = []
        approval = {
            "token": "approval-token-overview-123",
            "id": 72,
            "status": "pending",
            "expires_at": "2026-12-09T23:59:59+00:00",
        }

        def fake_retrieve(**kwargs):
            retrieval_calls.append(dict(kwargs))
            return [] if len(retrieval_calls) == 1 else [_sports_row()]

        with patch("src.query_router.route_query", return_value=routed), \
             patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
             patch("src.youtube_consent.create_approval", return_value=approval), \
             patch(
                 "src.youtube_on_demand_discovery.discover_and_acquire",
                 side_effect=AssertionError("No acquisition may run before approval"),
             ):
            result = _execute_answer_question_with_rag_unchecked(
                question,
                top_k=5,
                discovery_config=OnDemandDiscoveryConfig(enabled=True),
                newspaper_discovery=False,
                date_window=parse_date_window("", preset="last_24h"),
            )

        self.assertEqual(len(retrieval_calls), 2, "Pre-approval fallback may widen locally but must not acquire")
        self.assertTrue(result["approval_required"])
        self.assertIn("خلال آخر 7 أيام", result["answer"])
        self.assertNotIn("آخر 1 أيام", result["answer"])
        self.assertIn("لا تتوفر في الأرشيف تقارير جديدة", result["answer"])
        self.assertFalse(result.get("insufficient_evidence", False))
        self.assertEqual(result["approval"]["token"], approval["token"])


class ConsentLifecycleRegressionTests(unittest.TestCase):
    def test_pending_approval_never_starts_the_job(self):
        import src.youtube_consent as consent

        row = {
            "id": 91,
            "request_id": "11111111-1111-1111-1111-111111111111",
            "conversation_id": "22222222-2222-2222-2222-222222222222",
            "question": SPORTS_TRANSFER_QUESTION,
            "governorate": None,
            "category": None,
            "days": None,
            "top_k": 5,
            "source_types": ["newspaper", "youtube"],
            "date_window": parse_date_window("", preset="last_24h").as_dict(),
            "history": [],
            "status": "pending",
        }
        with patch("src.youtube_consent._load_row", return_value=row), \
             patch("src.youtube_consent._mark_processing") as mark_processing, \
             patch("src.rag_engine.answer_question_with_rag") as engine:
            result = consent.run_approved_discovery(91)

        engine.assert_not_called()
        mark_processing.assert_not_called()
        self.assertEqual(result["status"], "pending")

    def test_approved_job_uses_original_question_and_stored_date_window(self):
        import src.youtube_consent as consent

        question = SPORTS_TRANSFER_QUESTION
        stored_window = parse_date_window("", preset="last_24h")
        row = {
            "id": 92,
            "request_id": "11111111-1111-1111-1111-111111111111",
            "conversation_id": "22222222-2222-2222-2222-222222222222",
            "question": question,
            "governorate": None,
            "category": None,
            "days": None,
            "top_k": 5,
            "source_types": ["newspaper", "youtube"],
            "date_window": stored_window.as_dict(),
            "history": [],
            "status": "approved",
        }
        seen: list[dict] = []
        completed: list[dict] = []
        engine_result = {
            "answer": "إجابة ما بعد البحث",
            "sources": [{"ref_index": 1}],
            "cited_indices": [1],
        }

        def fake_engine(**kwargs):
            seen.append(dict(kwargs))
            return dict(engine_result)

        with patch("src.youtube_consent._load_row", return_value=row), \
             patch("src.youtube_consent._mark_processing", return_value=True), \
             patch("src.youtube_consent._complete", side_effect=lambda _id, payload, **_kw: completed.append(dict(payload))), \
             patch("src.rag_engine.answer_question_with_rag", side_effect=fake_engine), \
             patch(
                 "src.newspaper_on_demand_discovery.NewspaperDiscoveryConfig.from_env",
                 return_value=type("C", (), {"enabled": True})(),
             ):
            consent.run_approved_discovery(92)

        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["question"], question)
        self.assertTrue(seen[0]["discovery_approved"])
        self.assertIsNotNone(seen[0]["date_window"])
        self.assertEqual(seen[0]["date_window"].preset, "last_24h")
        self.assertEqual(
            seen[0]["date_window"].date_from.isoformat(),
            stored_window.date_from.isoformat(),
        )
        self.assertEqual(len(completed), 1)

    def test_completed_payload_cannot_re_emit_a_pending_approval(self):
        import src.youtube_consent as consent

        executed: list[tuple] = []

        class FakeCursor:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params):
                executed.append((sql, params))

            def fetchone(self):
                return {"id": 93}

        class FakeConnection:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def cursor(self):
                return FakeCursor()

            def commit(self):
                pass

        payload = {
            "answer": "إجابة",
            "sources": [{"ref_index": 1}],
            "approval": {"token": "must-not-leak"},
            "approval_required": True,
            "discovery": {"approval": {"token": "must-not-leak"}, "used": True},
        }
        with patch("src.youtube_consent._connect", return_value=FakeConnection()):
            consent._complete(93, payload)

        stored = next(
            params[0].adapted
            for sql, params in executed
            if "UPDATE rag_discovery_approvals" in sql
        )
        self.assertFalse(stored["approval_required"])
        self.assertNotIn("approval", stored)
        self.assertNotIn("approval", stored["discovery"])
        self.assertTrue(stored["evidence_found"])
        self.assertFalse(stored["insufficient_evidence"])


if __name__ == "__main__":
    unittest.main()
