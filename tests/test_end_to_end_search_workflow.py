"""End-to-end regression suite for the on-demand search workflow.

The suite is intentionally deterministic: no live YouTube, LLM, embedding, or
production database calls are required for the 36 scenario tests.  A separate
integration class exercises the real persisted consent and conversation tables
against the disposable test database when it is available.

Scenario groups
---------------
1-12   question specificity, entity/location/claim validation, evidence grouping
13-21  dual-source retrieval, consent gate, bounded discovery, second retrieval
22-31  one authoritative consent state machine and exactly-once completion
32-35  conversation idempotency, limits, follow-ups, topic isolation
36     Cairo dates, Arabic temporal expressions, honest coverage gaps

The persisted lifecycle class at the bottom exercises the same flow against a
disposable `*_test` PostgreSQL database when one is available; it skips cleanly
otherwise and never touches the production database.
"""
from __future__ import annotations

import importlib
import json
import os
import unittest
import uuid
from datetime import date, datetime
from io import BytesIO
from unittest.mock import patch

import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi.testclient import TestClient

import api.chat_sessions as chat_sessions
import src.youtube_consent as consent
from src.arabic_query import is_broad_domain_request, is_gold_price_question
from api.chat_sessions import (
    ConversationLimitReached,
    IdempotencyConflict,
    complete_question,
    get_conversation,
    start_question,
)
from src.date_window import CAIRO_TZ, parse_date_window
from src.db_loader import get_db_config
from src.query_router import (
    RoutedQuery,
    is_conversational_followup,
    resolve_conversational_followup,
    route_query_fast_path,
)
from src.rag_engine import (
    _build_person_identity_clarification,
    _execute_answer_question_with_rag_unchecked,
    _insufficient_evidence_result,
    answer_question_with_rag_stream,
)
from src.rag_evidence_assessment import (
    _group_related_chunks,
    assess_evidence,
    extract_question_terms,
)
from src.youtube_on_demand_config import OnDemandDiscoveryConfig


SPORTS_TRANSFER_QUESTION = (
    "ما آخر تطورات صفقة انتقال لاعب مصري جديد إلى الدوري الياباني اليوم؟"
)
MINYA_TORNADO_QUESTION = "هل ضرب إعصار مدينة المنيا اليوم؟"
ASSIUT_QUESTION = "ما آخر أخبار محافظة أسيوط؟"
WARRAQ_FIRE_QUESTION = "ما تفاصيل حريق الوراق؟"
GEM_ASWAN_QUESTION = "ما تفاصيل حفل افتتاح المتحف المصري الكبير في أسوان عام 2026؟"

WARRAQ_INCIDENT_TEXT = (
    "اندلع حريق في منطقة الوراق، وسيطرت الحماية المدنية على النيران، "
    "وأسفر الحريق عن خسائر مادية دون إصابات. وقالت النيابة إنها تحقق في أسباب الحريق."
)


class _MockResponse(BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def _llm_patch(answer: str):
    def mock_urlopen(request, timeout=None):
        return _MockResponse(
            json.dumps({"choices": [{"message": {"content": answer}}]}).encode("utf-8")
        )

    return patch("src.rag_engine.urllib.request.urlopen", side_effect=mock_urlopen)


def _newspaper_row(
    article_id: int,
    title: str,
    chunks: list[str],
    *,
    summary: str = "",
    source_id: str | None = None,
) -> dict:
    return {
        "source_type": "newspaper",
        "article_id": article_id,
        "source_id": source_id or f"np-{article_id}",
        "title": title,
        "summary_generated": summary,
        "chunks": list(chunks),
        "canonical_url": f"https://paper.example.invalid/{article_id}",
        "published_at": "2026-12-09T10:00:00+00:00",
        "source_name": "صحيفة تجريبية",
        "category": "حوادث",
        "governorate": None,
        "score": 0.9,
    }


def _youtube_row(
    video_id: str,
    chunks: list[str],
    *,
    timed: list[tuple[str, int, int]] | None = None,
) -> dict:
    return {
        "source_type": "youtube",
        "article_id": None,
        "source_id": video_id,
        "title": "فيديو تجريبي",
        "summary_generated": "",
        "chunks": list(chunks),
        "_timed_chunks": list(timed or []),
        "evidence_start_ms": timed[0][1] if timed else None,
        "evidence_end_ms": timed[0][2] if timed else None,
        "canonical_url": f"https://www.youtube.com/watch?v={video_id}",
        "published_at": "2026-12-09T10:00:00+00:00",
        "source_name": "قناة تجريبية",
        "category": "حوادث",
        "governorate": None,
        "score": 0.9,
        "transcript_provenance": "youtube_auto_caption",
    }


def _warraq_newspaper_row() -> dict:
    return _newspaper_row(
        501,
        "حريق في الوراق",
        [WARRAQ_INCIDENT_TEXT],
        summary="سيطرة الحماية المدنية على حريق الوراق",
    )


def _warraq_youtube_row() -> dict:
    return _youtube_row(
        "vid-warraq",
        [WARRAQ_INCIDENT_TEXT],
        timed=[(WARRAQ_INCIDENT_TEXT, 1000, 12000)],
    )


def _pending_approval() -> dict:
    return {
        "token": "approval-token-scenario-123456",
        "id": 700,
        "request_id": "11111111-1111-1111-1111-111111111111",
        "status": "pending",
        "state": "pending_approval",
        "expires_at": "2026-12-10T23:59:59+00:00",
        "approval_required": True,
    }


def _run_empty_retrieval_engine(
    question: str,
    routed: RoutedQuery,
    *,
    source_types: tuple[str, ...] | None = None,
    newspaper_discovery: bool = True,
    date_window=None,
):
    """Run the engine with no archive evidence and forbid all acquisition."""
    approval = _pending_approval()
    approvals: list[dict] = []
    retrieval_calls: list[dict] = []

    def fake_retrieve(**kwargs):
        retrieval_calls.append(dict(kwargs))
        return []

    def fake_approval(**kwargs):
        approvals.append(dict(kwargs))
        return dict(approval)

    with patch("src.query_router.route_query", return_value=routed), \
         patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
         patch("src.youtube_consent.create_approval", side_effect=fake_approval), \
         patch(
             "src.youtube_on_demand_discovery.should_attempt_discovery",
             return_value=(True, "test"),
         ), \
         patch(
             "src.newspaper_on_demand_discovery.should_attempt_newspaper_discovery",
             return_value=(True, "test"),
         ), \
         patch(
             "src.youtube_on_demand_discovery.discover_and_acquire",
             side_effect=AssertionError("YouTube acquisition ran before approval"),
         ), \
         patch(
             "src.newspaper_on_demand_discovery.discover_and_acquire_newspapers",
             side_effect=AssertionError("Newspaper acquisition ran before approval"),
         ):
        result = _execute_answer_question_with_rag_unchecked(
            question,
            top_k=5,
            source_types=source_types,
            discovery_config=OnDemandDiscoveryConfig(enabled=True),
            newspaper_discovery=newspaper_discovery,
            date_window=date_window or parse_date_window("", preset="last_24h"),
        )
    return result, approvals, retrieval_calls


class QuestionSpecificityTests(unittest.TestCase):
    """Scenarios 1-12: specific questions never widen; weak evidence is rejected."""

    def test_01_specific_transfer_claim_is_not_a_broad_sports_digest(self):
        self.assertFalse(is_broad_domain_request(SPORTS_TRANSFER_QUESTION))
        routed = route_query_fast_path(SPORTS_TRANSFER_QUESTION)
        self.assertIsNotNone(routed)
        self.assertFalse(routed.broad_domain)
        self.assertIsNone(routed.domain)

        result, approvals, _ = _run_empty_retrieval_engine(
            SPORTS_TRANSFER_QUESTION,
            RoutedQuery(
                intent="news_search",
                original_query=SPORTS_TRANSFER_QUESTION,
                category="رياضة",
            ),
        )
        self.assertTrue(result["insufficient_evidence"])
        self.assertTrue(result["approval_required"])
        self.assertEqual(result["sources"], [])
        self.assertNotIn("أبرز التطورات في المجال الرياضي", result["answer"])
        self.assertEqual(len(approvals), 1)

    def test_02_genuine_domain_overviews_remain_broad(self):
        for question in (
            "أحوال مصر الرياضية",
            "ما آخر تطورات الرياضة في مصر؟",
            "ما أخبار قطاع الصحة والمستشفيات؟",
            "وماذا عن الاقتصاد؟",
        ):
            with self.subTest(question=question):
                self.assertTrue(is_broad_domain_request(question))

    def test_03_concrete_team_or_competition_is_not_a_sector_overview(self):
        for question in ("أخبار الأهلي", "مباراة الأهلي اليوم", "أخبار البورصة"):
            with self.subTest(question=question):
                self.assertFalse(is_broad_domain_request(question))

    def test_04_disaster_premise_is_investigated_not_assumed(self):
        self.assertFalse(is_broad_domain_request(MINYA_TORNADO_QUESTION))
        result, approvals, _ = _run_empty_retrieval_engine(
            MINYA_TORNADO_QUESTION,
            RoutedQuery(
                intent="news_search",
                original_query=MINYA_TORNADO_QUESTION,
                governorate="المنيا",
            ),
        )
        self.assertTrue(result["insufficient_evidence"])
        self.assertTrue(result["approval_required"])
        self.assertIn("لم أجد دليلًا", result["answer"])
        self.assertNotIn("ضرب إعصار مدينة المنيا اليوم", result["answer"])
        self.assertEqual(len(approvals), 1)

    def test_05_assiut_query_requires_local_evidence_not_a_national_generic(self):
        generic = _newspaper_row(
            601,
            "أخبار مصر",
            ["شهدت مصر اليوم تطورات سياسية واقتصادية جديدة على المستوى الوطني."],
            summary="تطورات عامة",
        )
        local = _newspaper_row(
            602,
            "أخبار أسيوط",
            ["شهدت محافظة أسيوط اليوم افتتاح مشروع جديد، وأعلن المحافظ عن خطة لتطوير الطرق."],
            summary="افتتاح مشروع في أسيوط",
        )
        rejected = assess_evidence(ASSIUT_QUESTION, [generic])
        accepted = assess_evidence(ASSIUT_QUESTION, [local])
        self.assertFalse(rejected.sufficient)
        self.assertEqual(rejected.reason, "insufficient_location_coverage")
        self.assertTrue(accepted.sufficient)

    def test_06_warraq_fire_detail_requires_substantive_incident_reporting(self):
        commentary = _newspaper_row(
            603,
            "حكم شرعي",
            [
                "قال الشيخ إن من يحرق نفسه فهو آثم، وذلك بعد حريق وقع في الوراق منذ أيام، "
                "ولا توجد تفاصيل عن الحادث."
            ],
        )
        accepted = assess_evidence(WARRAQ_FIRE_QUESTION, [_warraq_newspaper_row()])
        rejected = assess_evidence(WARRAQ_FIRE_QUESTION, [commentary])
        self.assertTrue(accepted.sufficient)
        self.assertFalse(rejected.sufficient)
        self.assertEqual(rejected.reason, "absence_only_mention")

    def test_07_gem_aswan_premise_rejects_a_wrong_location_article(self):
        giza = _newspaper_row(
            604,
            "افتتاح المتحف المصري الكبير",
            [
                "أعلنت الحكومة تفاصيل حفل افتتاح المتحف المصري الكبير في الجيزة عام 2026، "
                "بحضور رسمي وشعبي."
            ],
        )
        aswan = _newspaper_row(
            605,
            "افتتاح المتحف المصري الكبير",
            [
                "أعلنت الحكومة تفاصيل حفل افتتاح المتحف المصري الكبير في أسوان عام 2026، "
                "بحضور رسمي وشعبي."
            ],
        )
        self.assertFalse(assess_evidence(GEM_ASWAN_QUESTION, [giza]).sufficient)
        self.assertTrue(assess_evidence(GEM_ASWAN_QUESTION, [aswan]).sufficient)

    def test_08_incidental_keyword_mention_is_not_evidence(self):
        terms = extract_question_terms("ما تفاصيل حريق الوراق؟")
        incidental = _newspaper_row(
            606,
            "موضوع عام",
            [
                "تحدث المقال عن مدينة الوراق ثم انتقل للحديث عن أسعار الذهب والاقتصاد، "
                "وذكر حريقا قديما في سطر عابر دون أي تفاصيل عن الواقعة."
            ],
        )
        assessment = assess_evidence("ما تفاصيل حريق الوراق؟", [incidental])
        self.assertTrue(terms.claim_terms)
        self.assertFalse(assessment.sufficient)

    def test_09_metadata_only_and_fragment_youtube_are_never_answer_evidence(self):
        metadata_only = _youtube_row("vid-meta", [])
        metadata_only["title"] = "تفاصيل حريق الوراق اليوم"
        metadata_only["summary_generated"] = "حريق الوراق"
        metadata_assessment = assess_evidence(WARRAQ_FIRE_QUESTION, [metadata_only])
        self.assertFalse(metadata_assessment.sufficient)
        self.assertEqual(metadata_assessment.reason, "low_quality_transcript")

        # A one-word auto-caption fragment is not evidence either, even when the
        # video title matches the question exactly.
        fragment = _youtube_row("vid-fragment", ["حر"], timed=[("حر", 0, 1000)])
        fragment["title"] = "تفاصيل حريق الوراق اليوم"
        fragment_assessment = assess_evidence(WARRAQ_FIRE_QUESTION, [fragment])
        self.assertFalse(fragment_assessment.sufficient)
        self.assertEqual(fragment_assessment.reason, "low_quality_transcript")
        self.assertEqual(fragment_assessment.usable_items, [])

    def test_10_related_chunks_from_the_same_video_are_aggregated(self):
        rows = [
            _youtube_row(
                "vid-agg",
                ["اندلع حريق في منطقة الوراق."],
                timed=[("اندلع حريق في منطقة الوراق.", 0, 5000)],
            ),
            _youtube_row(
                "vid-agg",
                ["سيطرت الحماية المدنية على النيران وأسفر الحريق عن خسائر مادية."],
                timed=[
                    ("سيطرت الحماية المدنية على النيران وأسفر الحريق عن خسائر مادية.", 10000, 15000)
                ],
            ),
        ]
        grouped = _group_related_chunks([dict(row) for row in rows])
        self.assertEqual(len(grouped), 1)
        self.assertTrue(assess_evidence(WARRAQ_FIRE_QUESTION, rows).sufficient)

    def test_11_related_chunks_from_the_same_article_are_aggregated(self):
        rows = [
            _newspaper_row(607, "حريق الوراق", ["اندلع حريق في الوراق."]),
            _newspaper_row(
                607,
                "حريق الوراق",
                ["سيطرت الحماية المدنية وأسفر الحريق عن خسائر."],
                source_id="np-607",
            ),
        ]
        grouped = _group_related_chunks([dict(row) for row in rows])
        self.assertEqual(len(grouped), 1)
        self.assertTrue(assess_evidence(WARRAQ_FIRE_QUESTION, rows).sufficient)

    def test_12_distant_segments_in_a_long_video_are_not_stitched(self):
        long_video = _youtube_row(
            "vid-long",
            [
                "تحدثنا في هذا اللقاء عن الوراق وأهلها.",
                "ثم انتقلنا للحديث عن أسعار الذهب والاقتصاد.",
                "وخلال الفقرة الأخيرة ناقشنا حريقا وقع في مكان آخر.",
                "وفي ختام الحلقة تحدثنا عن الرياضة.",
            ],
            timed=[
                ("تحدثنا في هذا اللقاء عن الوراق وأهلها.", 0, 30000),
                ("ثم انتقلنا للحديث عن أسعار الذهب والاقتصاد.", 120000, 150000),
                ("وخلال الفقرة الأخيرة ناقشنا حريقا وقع في مكان آخر.", 240000, 270000),
                ("وفي ختام الحلقة تحدثنا عن الرياضة.", 360000, 390000),
            ],
        )
        self.assertFalse(assess_evidence(WARRAQ_FIRE_QUESTION, [long_video]).sufficient)


class RetrievalAndDiscoveryTests(unittest.TestCase):
    """Scenarios 13-21: dual-source retrieval, consent gate, second pass."""

    def test_13_initial_retrieval_queries_both_sources_with_date_bounds(self):
        window = parse_date_window("", preset="last_24h")
        result, approvals, retrieval_calls = _run_empty_retrieval_engine(
            WARRAQ_FIRE_QUESTION,
            RoutedQuery(intent="news_search", original_query=WARRAQ_FIRE_QUESTION),
            date_window=window,
        )
        self.assertEqual(len(retrieval_calls), 1)
        first = retrieval_calls[0]
        self.assertIsNone(first.get("source_types"), "No source filter means both archives")
        self.assertEqual(first.get("date_from"), window.date_from.isoformat())
        self.assertEqual(first.get("date_to"), window.date_to.isoformat())
        self.assertTrue(result["approval_required"])
        self.assertEqual(len(approvals), 1)

    def test_14_no_youtube_discovery_before_explicit_approval(self):
        result, approvals, _ = _run_empty_retrieval_engine(
            WARRAQ_FIRE_QUESTION,
            RoutedQuery(intent="news_search", original_query=WARRAQ_FIRE_QUESTION),
        )
        self.assertTrue(result["approval_required"])
        self.assertEqual(len(approvals), 1)
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["discovery"].get("api_used"), False)

    def test_15_no_newspaper_discovery_before_explicit_approval(self):
        result, approvals, _ = _run_empty_retrieval_engine(
            WARRAQ_FIRE_QUESTION,
            RoutedQuery(intent="news_search", original_query=WARRAQ_FIRE_QUESTION),
            newspaper_discovery=True,
        )
        self.assertTrue(result["approval_required"])
        self.assertIn("newspaper", result["approval"].get("discovery_sources", []))
        self.assertEqual(len(approvals), 1)
        self.assertEqual(result["sources"], [])

    def test_16_insufficient_evidence_creates_exactly_one_pending_approval(self):
        result, approvals, _ = _run_empty_retrieval_engine(
            WARRAQ_FIRE_QUESTION,
            RoutedQuery(intent="news_search", original_query=WARRAQ_FIRE_QUESTION),
        )
        self.assertEqual(len(approvals), 1)
        self.assertEqual(result["approval"]["status"], "pending")
        self.assertFalse(result["discovery"].get("used"))
        self.assertEqual(result["discovery"].get("acquired"), [])

    def _run_approved_dual_source(self, *, acquire: bool):
        window = parse_date_window("", date_from="2026-12-09", date_to="2026-12-09")
        retrieval_calls: list[dict] = []
        newspaper_calls: list[dict] = []
        youtube_calls: list[dict] = []
        second_rows = [_warraq_newspaper_row(), _warraq_youtube_row()]

        def fake_retrieve(**kwargs):
            retrieval_calls.append(dict(kwargs))
            if len(retrieval_calls) == 1:
                return []
            return list(second_rows)

        def fake_newspaper(question, **kwargs):
            newspaper_calls.append({"question": question, **kwargs})
            return {
                "used": True,
                "enabled": True,
                "queries": ["حريق الوراق"],
                "candidates": 1,
                "selected": [{"url": "https://paper.example.invalid/new"}],
                "acquired": (
                    [{"url": "https://paper.example.invalid/new", "status": "indexed", "rag_available": True}]
                    if acquire else []
                ),
                "reused": [],
                "skipped": [],
                "errors": [],
                "evidence_after_discovery": False,
                "reason": "acquired_and_indexed" if acquire else "no_eligible_material",
            }

        def fake_youtube(question, **kwargs):
            youtube_calls.append({"question": question, **kwargs})
            return {
                "used": True,
                "enabled": True,
                "api_used": True,
                "queries": ["حريق الوراق"],
                "candidates": 1,
                "selected": [{"video_id": "vid-warraq"}],
                "acquired": (
                    [
                        {
                            "video_id": "vid-warraq",
                            "status": "indexed",
                            "reused": False,
                            "rag_available": True,
                        }
                    ]
                    if acquire else []
                ),
                "reused": [],
                "skipped": [],
                "errors": [],
                "suggestions": [],
                "evidence_after_discovery": False,
                "reason": "acquired_and_indexed" if acquire else "no_eligible_material",
            }

        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=WARRAQ_FIRE_QUESTION),
        ), patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
             patch(
                 "src.youtube_on_demand_discovery.should_attempt_discovery",
                 return_value=(True, "test"),
             ), \
             patch(
                 "src.newspaper_on_demand_discovery.should_attempt_newspaper_discovery",
                 return_value=(True, "test"),
             ), \
             patch(
                 "src.youtube_on_demand_discovery.discover_and_acquire",
                 side_effect=fake_youtube,
             ), \
             patch(
                 "src.newspaper_on_demand_discovery.discover_and_acquire_newspapers",
                 side_effect=fake_newspaper,
             ), \
             _llm_patch("اندلع حريق في الوراق وسيطرت الحماية المدنية على النيران [1][2]."):
            result = _execute_answer_question_with_rag_unchecked(
                WARRAQ_FIRE_QUESTION,
                top_k=5,
                discovery_config=OnDemandDiscoveryConfig(enabled=True),
                newspaper_discovery=True,
                discovery_approved=True,
                date_window=window,
            )
        return result, retrieval_calls, newspaper_calls, youtube_calls, window

    def test_17_approved_dual_source_discovery_runs_both_sources(self):
        result, retrieval_calls, newspaper_calls, youtube_calls, _ = (
            self._run_approved_dual_source(acquire=True)
        )
        self.assertEqual(len(newspaper_calls), 1)
        self.assertEqual(len(youtube_calls), 1)
        self.assertEqual(newspaper_calls[0]["question"], WARRAQ_FIRE_QUESTION)
        self.assertEqual(youtube_calls[0]["question"], WARRAQ_FIRE_QUESTION)
        self.assertFalse(result.get("approval_required", False))

    def test_18_second_retrieval_after_acquisition_includes_both_sources(self):
        result, retrieval_calls, _, _, _ = self._run_approved_dual_source(acquire=True)
        self.assertEqual(len(retrieval_calls), 2, "Acquisition must trigger one second retrieval")
        second = retrieval_calls[1]
        self.assertIsNone(second.get("source_types"))
        self.assertEqual(second.get("date_from"), "2026-12-09")
        self.assertEqual(second.get("date_to"), "2026-12-09")
        source_types = {src.get("source_type") for src in result.get("sources") or []}
        self.assertEqual(source_types, {"newspaper", "youtube"})
        youtube_source = next(
            src for src in result["sources"] if src.get("source_type") == "youtube"
        )
        self.assertEqual(youtube_source["evidence_start_ms"], 1000)
        self.assertEqual(youtube_source["evidence_end_ms"], 12000)
        self.assertEqual(
            youtube_source["transcript_provenance"], "youtube_auto_caption"
        )
        self.assertTrue(result["discovery"]["evidence_after_discovery"])
        self.assertTrue(result["discovery"]["youtube_evidence_after_discovery"])

    def test_19_no_second_retrieval_when_discovery_acquires_nothing(self):
        result, retrieval_calls, _, _, _ = self._run_approved_dual_source(acquire=False)
        self.assertEqual(len(retrieval_calls), 1, "No acquired/reused evidence means no second pass")
        self.assertTrue(result["insufficient_evidence"])
        self.assertFalse(result.get("approval_required", False))
        self.assertEqual(result["sources"], [])

    def test_20_pending_operation_never_executes_discovery(self):
        import src.youtube_consent as consent

        row = {
            "id": 711,
            "request_id": "11111111-1111-1111-1111-111111111111",
            "conversation_id": "22222222-2222-2222-2222-222222222222",
            "question": WARRAQ_FIRE_QUESTION,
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
            state = consent.run_approved_discovery(711)
        self.assertEqual(state["status"], "pending")
        engine.assert_not_called()
        mark_processing.assert_not_called()

    def test_21_reused_indexed_evidence_triggers_second_retrieval(self):
        window = parse_date_window("", date_from="2026-12-09", date_to="2026-12-09")
        retrieval_calls: list[dict] = []

        def fake_retrieve(**kwargs):
            retrieval_calls.append(dict(kwargs))
            return [] if len(retrieval_calls) == 1 else [_warraq_youtube_row()]

        def fake_youtube(question, **kwargs):
            return {
                "used": True,
                "enabled": True,
                "api_used": True,
                "queries": ["حريق الوراق"],
                "candidates": 1,
                "selected": [{"video_id": "vid-warraq"}],
                "acquired": [],
                "reused": [
                    {
                        "video_id": "vid-warraq",
                        "status_reason": "reused_active_transcript",
                        "reused": True,
                        "rag_available": True,
                    }
                ],
                "skipped": [],
                "errors": [],
                "suggestions": [],
                "evidence_after_discovery": False,
                "reason": "reused_active_transcript",
            }

        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=WARRAQ_FIRE_QUESTION),
        ), patch("src.rag_engine.hybrid_retrieve", side_effect=fake_retrieve), \
             patch(
                 "src.youtube_on_demand_discovery.should_attempt_discovery",
                 return_value=(True, "test"),
             ), \
             patch(
                 "src.youtube_on_demand_discovery.discover_and_acquire",
                 side_effect=fake_youtube,
             ), \
             _llm_patch("أفادت التقارير باندلاع حريق في الوراق [1]."):
            result = _execute_answer_question_with_rag_unchecked(
                WARRAQ_FIRE_QUESTION,
                top_k=5,
                source_types=("youtube",),
                discovery_config=OnDemandDiscoveryConfig(enabled=True),
                newspaper_discovery=False,
                discovery_approved=True,
                date_window=window,
            )
        self.assertEqual(len(retrieval_calls), 2)
        self.assertTrue(result["discovery"]["evidence_after_discovery"])
        self.assertTrue(result.get("sources"))


class _FakeCursor:
    """Small scripted cursor for deterministic DB-free unit tests."""

    def __init__(self, responses=None):
        self._responses = list(responses or [])
        self._current = None
        self.executions: list[tuple[str, object]] = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, sql, params=None):
        self.executions.append((sql, params))
        for marker, response in self._responses:
            if marker in sql:
                self._current = response
                return
        self._current = None

    def fetchone(self):
        return self._current


class _FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor
        self.closed = False
        self.commits = 0
        self.rollbacks = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


class ConsentStateMachineTests(unittest.TestCase):
    """Scenarios 22-31: one authoritative, exactly-once consent lifecycle."""

    def test_22_persisted_statuses_map_to_one_canonical_state_machine(self):
        expected = {
            "pending": "pending_approval",
            "approved": "approved",
            "processing": "running",
            "completed": "completed",
            "declined": "cancelled",
            "failed": "failed",
            "expired": "expired",
        }
        for persisted, canonical in expected.items():
            with self.subTest(persisted=persisted):
                self.assertEqual(consent.canonical_state(persisted), canonical)
        self.assertEqual(consent.canonical_state(None), "unknown")
        self.assertEqual(consent.canonical_state("not-a-status"), "unknown")

    def test_23_only_declared_transitions_are_legal(self):
        allowed = {
            consent.PENDING: {consent.APPROVED, consent.DECLINED, consent.EXPIRED},
            consent.APPROVED: {consent.PROCESSING},
            consent.PROCESSING: {consent.COMPLETED, consent.FAILED},
            consent.COMPLETED: set(),
            consent.DECLINED: set(),
            consent.FAILED: set(),
            consent.EXPIRED: set(),
        }
        statuses = list(allowed)
        for current in statuses:
            for target in statuses:
                with self.subTest(current=current, target=target):
                    self.assertEqual(
                        consent.can_transition(current, target),
                        target in allowed[current],
                    )
        self.assertFalse(consent.can_transition("pending", "processing"))
        self.assertFalse(consent.can_transition("completed", "processing"))
        self.assertFalse(consent.can_transition(None, "approved"))
        self.assertEqual(
            consent.TERMINAL_STATES,
            frozenset(
                {
                    consent.COMPLETED,
                    consent.DECLINED,
                    consent.FAILED,
                    consent.EXPIRED,
                }
            ),
        )

    def test_24_public_payload_exposes_one_operation_id_and_terminal_state(self):
        pending_row = {
            "id": 42,
            "request_id": "11111111-1111-1111-1111-111111111111",
            "conversation_id": "22222222-2222-2222-2222-222222222222",
            "question": WARRAQ_FIRE_QUESTION,
            "source_types": ["newspaper", "youtube"],
            "status": "pending",
            "created_at": "2026-12-09T10:00:00+00:00",
            "expires_at": "2026-12-10T10:00:00+00:00",
        }
        pending = consent._public(pending_row)
        self.assertEqual(pending["operation_id"], "discovery-42")
        self.assertEqual(pending["state"], "pending_approval")
        self.assertFalse(pending["terminal"])
        self.assertTrue(pending["approval_required"])

        completed_row = dict(pending_row)
        completed_row["status"] = "completed"
        completed_row["response"] = {"answer": "one answer", "approval_required": False}
        completed = consent._public(completed_row)
        self.assertEqual(completed["operation_id"], pending["operation_id"])
        self.assertEqual(completed["state"], "completed")
        self.assertTrue(completed["terminal"])
        self.assertFalse(completed["approval_required"])

    def test_25_repeated_approval_is_idempotent_and_never_double_spawns(self):
        spawned: list[tuple[int, bool]] = []

        def fake_spawn(approval_id, *, db_config=None, already_claimed=False):
            spawned.append((approval_id, already_claimed))
            return True

        claims = [
            ({"id": 7, "status": "processing", "state": "running"}, True, True),
            ({"id": 7, "status": "completed", "state": "completed"}, False, False),
            ({"id": 8, "status": "declined", "state": "cancelled"}, False, False),
            ({"id": 9, "status": "expired", "state": "expired"}, False, False),
        ]
        with patch(
            "src.youtube_consent._approve_and_claim", side_effect=claims
        ), patch(
            "src.youtube_consent._spawn_discovery_worker", side_effect=fake_spawn
        ):
            running = consent.start_approval("token-1")
            completed = consent.start_approval("token-1")
            declined = consent.start_approval("token-2")
            expired = consent.start_approval("token-3")

        self.assertEqual(len(spawned), 1)
        self.assertEqual(spawned[0], (7, True))
        self.assertEqual(running["status"], "processing")
        self.assertFalse(running["approval_required"])
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(declined["state"], "cancelled")
        self.assertEqual(expired["state"], "expired")

    def test_26_non_approved_operations_never_execute_discovery(self):
        for status, canonical in (
            ("pending", "pending_approval"),
            ("declined", "cancelled"),
            ("expired", "expired"),
            ("completed", "completed"),
        ):
            with self.subTest(status=status):
                row = {"id": 11, "status": status, "question": WARRAQ_FIRE_QUESTION}
                with patch("src.youtube_consent._load_row", return_value=row), patch(
                    "src.youtube_consent._mark_processing"
                ) as mark_processing, patch(
                    "src.rag_engine.answer_question_with_rag"
                ) as engine:
                    result = consent.run_approved_discovery(11)
                mark_processing.assert_not_called()
                engine.assert_not_called()
                self.assertEqual(result["state"], canonical)

    def test_27_completed_operation_never_re_executes(self):
        row = {"id": 12, "status": "completed", "question": WARRAQ_FIRE_QUESTION}
        with patch("src.youtube_consent._load_row", return_value=row), patch(
            "src.youtube_consent._mark_processing"
        ) as mark_processing, patch(
            "src.rag_engine.answer_question_with_rag"
        ) as engine:
            result = consent.run_approved_discovery(12, already_claimed=True)
        engine.assert_not_called()
        mark_processing.assert_not_called()
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["terminal"])

    def test_28_completion_only_from_running_and_never_reemits_approval(self):
        cursor = _FakeCursor([("UPDATE rag_discovery_approvals", {"id": 1})])
        connection = _FakeConnection(cursor)
        response = {
            "answer": "إجابة نهائية واحدة",
            "sources": [{"source_type": "newspaper", "title": "حريق الوراق"}],
            "discovery": {"used": True, "approval": {"token": "stale-token"}},
            "approval": {"token": "stale-token"},
            "insufficient_evidence": False,
            "approval_required": True,
        }
        with patch("src.youtube_consent._connect", return_value=connection):
            self.assertTrue(consent._complete(1, response))

        stored = getattr(cursor.executions[0][1][0], "adapted", None)
        self.assertIsInstance(stored, dict)
        self.assertEqual(stored["answer"], "إجابة نهائية واحدة")
        self.assertTrue(stored["evidence_found"])
        self.assertFalse(stored["insufficient_evidence"])
        self.assertFalse(stored["approval_required"])
        self.assertNotIn("approval", stored)
        self.assertNotIn("approval", stored.get("discovery") or {})
        self.assertEqual(sum(1 for key in stored if key == "answer"), 1)

        second_cursor = _FakeCursor([("UPDATE rag_discovery_approvals", None)])
        with patch(
            "src.youtube_consent._connect",
            return_value=_FakeConnection(second_cursor),
        ):
            self.assertFalse(consent._complete(1, response))

        empty_cursor = _FakeCursor([("UPDATE rag_discovery_approvals", {"id": 2})])
        with patch(
            "src.youtube_consent._connect",
            return_value=_FakeConnection(empty_cursor),
        ):
            self.assertTrue(consent._complete(2, {"answer": "no sources"}))
        empty_payload = empty_cursor.executions[0][1][0].adapted
        self.assertFalse(empty_payload["evidence_found"])
        self.assertTrue(empty_payload["insufficient_evidence"])
        self.assertFalse(empty_payload["approval_required"])

    def test_29_failure_only_from_running_and_never_overwrites_terminal(self):
        cursor = _FakeCursor([("UPDATE rag_discovery_approvals", {"id": 3})])
        with patch(
            "src.youtube_consent._connect",
            return_value=_FakeConnection(cursor),
        ):
            self.assertTrue(consent._fail(3, "RuntimeError: simulated"))
        self.assertEqual(cursor.executions[0][1][0], "RuntimeError: simulated")

        second_cursor = _FakeCursor([("UPDATE rag_discovery_approvals", None)])
        with patch(
            "src.youtube_consent._connect",
            return_value=_FakeConnection(second_cursor),
        ):
            self.assertFalse(consent._fail(3, "late failure"))
        for sql, _params in second_cursor.executions:
            self.assertIn("status='processing'", sql)

    def test_30_worker_start_failure_leaves_a_retryable_approved_state(self):
        spawned = []

        def fake_spawn(approval_id, *, db_config=None, already_claimed=False):
            spawned.append((approval_id, already_claimed))
            return False

        with patch(
            "src.youtube_consent._approve_and_claim",
            return_value=({"id": 8, "status": "processing"}, True, True),
        ), patch(
            "src.youtube_consent._spawn_discovery_worker", side_effect=fake_spawn
        ), patch(
            "src.youtube_consent._load_row",
            return_value={"id": 8, "status": "approved"},
        ), patch(
            "src.rag_engine.answer_question_with_rag"
        ) as engine:
            result = consent.start_approval("token-recover")

        self.assertEqual(len(spawned), 1)
        self.assertEqual(result["status"], "approved")
        self.assertFalse(result["approval_required"])
        self.assertFalse(result.get("terminal", False))
        engine.assert_not_called()

    def test_31_one_final_answer_and_one_completion_event_per_request(self):
        cursor = _FakeCursor([("UPDATE rag_discovery_approvals", {"id": 4})])
        response = {
            "answer": "الإجابة النهائية",
            "sources": [{"source_type": "newspaper", "title": "مصدر"}],
        }
        with patch(
            "src.youtube_consent._connect",
            return_value=_FakeConnection(cursor),
        ):
            self.assertTrue(consent._complete(4, response))
        with patch(
            "src.youtube_consent._connect",
            return_value=_FakeConnection(
                _FakeCursor([("UPDATE rag_discovery_approvals", None)])
            ),
        ):
            self.assertFalse(consent._complete(4, response))

        streamed_result = {
            "answer": "إجابة نهائية واحدة فقط",
            "sources": [{"source_type": "newspaper"}],
            "cited_indices": [1],
            "trace_id": "trace-stream",
        }
        with patch(
            "src.rag_engine._execute_answer_question_with_rag",
            return_value=streamed_result,
        ):
            events = [
                json.loads(line[len("data: "):])
                for line in answer_question_with_rag_stream(
                    WARRAQ_FIRE_QUESTION, top_k=5
                )
                if line.startswith("data: ")
            ]
        self.assertEqual(sum(event.get("type") == "final" for event in events), 1)
        self.assertEqual(sum(event.get("type") == "done" for event in events), 1)
        final_events = [event for event in events if event.get("type") == "final"]
        self.assertEqual(final_events[0]["answer"], "إجابة نهائية واحدة فقط")


class ConversationAndFollowupTests(unittest.TestCase):
    """Scenarios 32-35: idempotency, hard limits, follow-ups, topic isolation."""

    def test_32_persisted_request_replay_returns_cached_answer_without_increment(self):
        conversation_id = uuid.uuid4()
        request_id = uuid.uuid4()
        replay_cursor = _FakeCursor(
            [
                ("FOR UPDATE", {"question_count": 1}),
                (
                    "SELECT request_fingerprint",
                    {
                        "request_fingerprint": "fp-1",
                        "response_payload": {"answer": "cached answer", "sources": []},
                    },
                ),
            ]
        )
        replay_connection = _FakeConnection(replay_cursor)
        replayed = start_question(
            lambda: replay_connection, conversation_id, request_id, "fp-1"
        )
        self.assertIsNone(replayed.lease)
        self.assertEqual(replayed.cached_response["answer"], "cached answer")
        self.assertEqual(replayed.cached_response["question_count"], 1)
        self.assertTrue(replay_connection.closed)

        complete_cursor = _FakeCursor(
            [
                ("FOR UPDATE", {"question_count": 0}),
                ("SELECT request_fingerprint", None),
                ("INSERT INTO public.rag_conversation_requests", None),
                ("UPDATE public.rag_conversations", None),
            ]
        )
        complete_connection = _FakeConnection(complete_cursor)
        started = start_question(
            lambda: complete_connection, conversation_id, request_id, "fp-1"
        )
        self.assertIsNotNone(started.lease)
        completed = complete_question(
            started.lease, {"answer": "once", "sources": []}
        )
        self.assertEqual(completed["question_count"], 1)
        inserts = [
            params
            for sql, params in complete_cursor.executions
            if "INSERT INTO public.rag_conversation_requests" in sql
        ]
        self.assertEqual(len(inserts), 1)
        self.assertEqual(json.loads(inserts[0][3])["answer"], "once")

    def test_33_reusing_a_request_id_for_another_question_conflicts(self):
        conversation_id = uuid.uuid4()
        request_id = uuid.uuid4()
        cursor = _FakeCursor(
            [
                ("FOR UPDATE", {"question_count": 1}),
                (
                    "SELECT request_fingerprint",
                    {
                        "request_fingerprint": "different-fingerprint",
                        "response_payload": {"answer": "old"},
                    },
                ),
            ]
        )
        connection = _FakeConnection(cursor)
        with self.assertRaises(IdempotencyConflict):
            start_question(
                lambda: connection, conversation_id, request_id, "new-fingerprint"
            )
        self.assertTrue(connection.closed)
        self.assertFalse(
            any(
                "INSERT INTO public.rag_conversation_requests" in sql
                for sql, _params in cursor.executions
            )
        )

    def test_34_conversation_limit_rejects_the_fifth_question_offline(self):
        conversation_id = uuid.uuid4()
        request_id = uuid.uuid4()
        limit_cursor = _FakeCursor(
            [("FOR UPDATE", {"question_count": 4}), ("SELECT request_fingerprint", None)]
        )
        limit_connection = _FakeConnection(limit_cursor)
        with self.assertRaises(ConversationLimitReached) as caught:
            start_question(
                lambda: limit_connection, conversation_id, request_id, "fp-5"
            )
        self.assertEqual(caught.exception.question_count, 4)
        self.assertEqual(caught.exception.conversation_id, conversation_id)
        self.assertTrue(limit_connection.closed)

        accepted_cursor = _FakeCursor(
            [("FOR UPDATE", {"question_count": 3}), ("SELECT request_fingerprint", None)]
        )
        accepted_connection = _FakeConnection(accepted_cursor)
        started = start_question(
            lambda: accepted_connection, conversation_id, request_id, "fp-4"
        )
        self.assertIsNotNone(started.lease)
        self.assertEqual(started.lease.question_count, 3)
        accepted_connection.close()

    def test_35_gold_followups_resolve_but_new_topics_do_not_inherit_gold(self):
        gold_history = [
            {"role": "user", "content": "ما سعر الذهب اليوم؟"},
            {"role": "assistant", "content": "سعر الذهب عيار 24 اليوم ..."},
        ]
        resolved, used = resolve_conversational_followup("وعيار 21؟", gold_history)
        self.assertTrue(used)
        self.assertIn("عيار 21", resolved)
        self.assertTrue(is_gold_price_question(resolved))

        resolved_date, used = resolve_conversational_followup("وغدا؟", gold_history)
        self.assertTrue(used)
        self.assertIn("غدا", resolved_date)
        self.assertNotIn("اليوم", resolved_date)
        self.assertTrue(is_gold_price_question(resolved_date))

        for new_topic in (
            "وماذا عن الفضة؟",
            "ما أخبار أسوان اليوم؟",
            "ما تفاصيل حريق الوراق؟",
            "هل ارتفع الذهب اليوم؟",
        ):
            with self.subTest(new_topic=new_topic):
                resolved, used = resolve_conversational_followup(
                    new_topic, gold_history
                )
                self.assertFalse(used)
                self.assertEqual(resolved, new_topic)
                self.assertFalse(is_gold_price_question(resolved))

        resolved, used = resolve_conversational_followup(
            "وماذا عن الاقتصاد؟", gold_history
        )
        self.assertTrue(used)
        self.assertFalse(is_gold_price_question(resolved))

        standalone = "ما سعر الذهب عيار 21 اليوم؟"
        resolved, used = resolve_conversational_followup(standalone, gold_history)
        self.assertFalse(used)
        self.assertEqual(resolved, standalone)

        # A genuine governorate-only continuation still works after the
        # topic-isolation guard.
        cairo_history = [{"role": "user", "content": "ما أخبار القاهرة اليوم؟"}]
        resolved, used = resolve_conversational_followup("والجيزة؟", cairo_history)
        self.assertTrue(used)
        self.assertIn("الجيزة", resolved)


class CairoDateAndCoverageTests(unittest.TestCase):
    """Scenario 36: Cairo-local dates and honest coverage-gap reporting."""

    def test_36_cairo_dates_and_honest_coverage_gaps(self):
        fixed_now = datetime(2026, 12, 9, 22, 30, tzinfo=CAIRO_TZ)
        today = parse_date_window("ما أخبار مصر اليوم؟", now=fixed_now)
        self.assertEqual(today.preset, "last_24h")
        self.assertEqual(today.date_from, date(2026, 12, 8))
        self.assertEqual(today.date_to, date(2026, 12, 9))
        self.assertEqual(today.label_ar, "آخر 24 ساعة")
        self.assertTrue(today.interpreted_from_question)
        self.assertEqual(
            today.published_before.astimezone(CAIRO_TZ),
            fixed_now,
        )

        yesterday = parse_date_window("ما أخبار مصر أمس؟", now=fixed_now)
        self.assertEqual(yesterday.preset, "yesterday")
        self.assertEqual(yesterday.date_from, date(2026, 12, 8))
        self.assertEqual(yesterday.date_to, date(2026, 12, 8))
        self.assertTrue(yesterday.interpreted_from_question)
        self.assertEqual(
            yesterday.published_after.astimezone(CAIRO_TZ),
            datetime(2026, 12, 8, 0, 0, tzinfo=CAIRO_TZ),
        )
        self.assertEqual(
            yesterday.published_before.astimezone(CAIRO_TZ),
            datetime(2026, 12, 9, 0, 0, tzinfo=CAIRO_TZ),
        )
        self.assertEqual(
            yesterday.retrieval_kwargs(),
            {
                "date_from": "2026-12-08",
                "date_to": "2026-12-08",
                "date_basis": "published_at",
            },
        )

        assessment = assess_evidence(MINYA_TORNADO_QUESTION, [])
        gap = _insufficient_evidence_result(
            question=MINYA_TORNADO_QUESTION,
            assessment=assessment,
            discovery={},
            target_date="2026-12-09",
            governorate="المنيا",
            category=None,
        )
        self.assertIn("لم أجد دليلًا", gap["answer"])
        self.assertIn("لم تتوفر تغطية موثوقة", gap["answer"])
        self.assertTrue(gap["insufficient_evidence"])
        self.assertEqual(gap["sources"], [])


class PersonIdentityAndCompletionConsistencyTests(unittest.TestCase):
    """Additional regressions for a bare-name entity collision and completion text."""

    @staticmethod
    def _naguib_item() -> dict:
        title = (
            "على الهواء مباشرة.. وفاة الإعلامي الليبي محمد نجيب بوزوده "
            "أثناء تقديم برنامجه (فيديو)"
        )
        quote = (
            "توفي الإعلامي الليبي محمد نجيب بوزوده أثناء تقديم برنامجه "
            "على الهواء مباشرة."
        )
        return {
            "article_id": 72933,
            "title": title,
            "summary_generated": quote,
            "chunks": [quote],
            "source_name": "المصري اليوم",
            "category": "حوادث",
            "governorate": None,
            "canonical_url": "https://paper.example.invalid/72933",
            "source_type": "newspaper",
            "source_id": "https://paper.example.invalid/72933",
            "score": 1.0,
        }

    def test_37_bare_person_name_collision_returns_a_qualified_clarification(self):
        with patch(
            "src.rag_engine._longer_person_entity_name",
            return_value="محمد نجيب بوزوده",
        ):
            result = _build_person_identity_clarification(
                "من هو محمد نجيب؟", [self._naguib_item()], 5
            )
        self.assertIsNotNone(result)
        self.assertTrue(result["identity_clarification"])
        self.assertTrue(result["ambiguous_person_name"])
        self.assertFalse(result["approval_required"])
        self.assertIn("يحتمل أكثر من شخص", result["answer"])
        self.assertIn("محمد نجيب بوزوده", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["article_id"], 72933)
        self.assertIn(
            "محمد نجيب بوزوده", result["sources"][0]["supporting_quote"]
        )

    def test_38_full_name_or_unambiguous_person_does_not_trigger_clarification(self):
        # Even if the lookup returns the same full name, a question that already
        # contains it is not a bare ambiguous name.
        with patch(
            "src.rag_engine._longer_person_entity_name",
            return_value="محمد نجيب بوزوده",
        ):
            self.assertIsNone(
                _build_person_identity_clarification(
                    "من هو محمد نجيب بوزوده؟", [self._naguib_item()], 5
                )
            )
        with patch(
            "src.rag_engine._longer_person_entity_name", return_value=None
        ):
            self.assertIsNone(
                _build_person_identity_clarification(
                    "من هو مجدي يعقوب؟",
                    [
                        {
                            "article_id": 2,
                            "title": "مؤسسة مجدي يعقوب تتوسع في أسوان",
                            "summary_generated": "أعلنت مؤسسة مجدي يعقوب افتتاح جناح جديد.",
                            "chunks": ["أعلنت مؤسسة مجدي يعقوب افتتاح جناح جديد."],
                            "source_name": "المصري اليوم",
                            "category": "صحة",
                            "governorate": "أسوان",
                            "canonical_url": "https://paper.example.invalid/2",
                            "source_type": "newspaper",
                            "score": 1.0,
                        }
                    ],
                    5,
                )
            )
        with patch(
            "src.rag_engine._longer_person_entity_name",
            return_value="محمد نجيب بوزوده",
        ):
            self.assertIsNone(
                _build_person_identity_clarification(
                    "من هو محمد نجيب في المنيا؟", [self._naguib_item()], 5
                )
            )

    def test_39_post_discovery_insufficient_answer_never_asks_for_approval_again(self):
        assessment = assess_evidence(MINYA_TORNADO_QUESTION, [])
        result = _insufficient_evidence_result(
            question=MINYA_TORNADO_QUESTION,
            assessment=assessment,
            discovery={"used": True, "approval_required": True},
            target_date="2026-12-09",
            governorate="المنيا",
            category=None,
        )
        self.assertTrue(result["answer"].startswith("بعد البحث الإضافي"))
        self.assertFalse(result["approval_required"])
        self.assertNotIn("approval", result)
        self.assertNotIn("موافقة مطلوبة", result["answer"])


class PersistedLifecycleIntegrationTests(unittest.TestCase):
    """Full approval/conversation lifecycle against a disposable test database."""

    TEST_DB = os.getenv("RAG_LIFECYCLE_TEST_DB", "egypt_news_rag_public_test")

    @classmethod
    def setUpClass(cls):
        cls.cfg = dict(get_db_config())
        cls.cfg["dbname"] = cls.TEST_DB
        try:
            connection = psycopg2.connect(**cls.cfg, connect_timeout=3)
        except Exception as exc:  # pragma: no cover - environment dependent
            raise unittest.SkipTest(
                f"disposable test database {cls.TEST_DB!r} unavailable: {exc}"
            )
        try:
            with connection.cursor() as cur:
                cur.execute(
                    """SELECT to_regclass('public.rag_discovery_approvals'),
                              to_regclass('public.rag_conversations'),
                              to_regclass('public.rag_conversation_requests')"""
                )
                if any(item is None for item in cur.fetchone()):
                    raise unittest.SkipTest(
                        "disposable test database is missing required tables"
                    )
        finally:
            connection.close()

    def setUp(self):
        self.approval_ids: list[int] = []
        self.conversation_ids: list[str] = []

    def tearDown(self):
        if not self.approval_ids and not self.conversation_ids:
            return
        connection = psycopg2.connect(**self.cfg, connect_timeout=5)
        try:
            with connection.cursor() as cur:
                if self.approval_ids:
                    cur.execute(
                        "DELETE FROM public.rag_discovery_approvals WHERE id = ANY(%s::bigint[])",
                        (self.approval_ids,),
                    )
                if self.conversation_ids:
                    cur.execute(
                        "DELETE FROM public.rag_conversation_requests WHERE conversation_id = ANY(%s::uuid[])",
                        (self.conversation_ids,),
                    )
                    cur.execute(
                        "DELETE FROM public.rag_conversations WHERE conversation_id = ANY(%s::uuid[])",
                        (self.conversation_ids,),
                    )
            connection.commit()
        finally:
            connection.close()

    def _create_approval(self) -> dict:
        approval = consent.create_approval(
            question=WARRAQ_FIRE_QUESTION,
            conversation_id=uuid.uuid4(),
            request_id=uuid.uuid4(),
            source_types=("newspaper", "youtube"),
            date_window=parse_date_window(
                "", date_from="2026-12-09", date_to="2026-12-09"
            ),
            db_config=self.cfg,
        )
        self.approval_ids.append(int(approval["id"]))
        return approval

    def _connection_factory(self):
        def factory():
            connection = psycopg2.connect(
                **self.cfg, cursor_factory=RealDictCursor, connect_timeout=5
            )
            connection.set_client_encoding("UTF8")
            return connection

        return factory

    def test_approved_operation_runs_once_and_completes_with_one_final_answer(self):
        approval = self._create_approval()
        token = approval["token"]
        spawn_calls: list[tuple[int, bool]] = []
        final_payload = {
            "answer": "اندلع حريق في الوراق وسيطرت الحماية المدنية على النيران [1].",
            "sources": [
                {
                    "source_type": "newspaper",
                    "article_id": 501,
                    "title": "حريق الوراق",
                    "category": "حوادث",
                    "governorate": None,
                    "canonical_url": "https://paper.example.invalid/501",
                    "score": 1.0,
                }
            ],
            "cited_indices": [1],
            "insufficient_evidence": False,
            "discovery": {"used": True, "approval": {"token": "must-be-removed"}},
            "approval": {"token": "must-be-removed"},
            "approval_required": True,
        }

        def fake_spawn(approval_id, *, db_config=None, already_claimed=False):
            spawn_calls.append((approval_id, already_claimed))
            with patch(
                "src.rag_engine.answer_question_with_rag",
                return_value=dict(final_payload),
            ):
                consent.run_approved_discovery(
                    approval_id, db_config=db_config, already_claimed=True
                )
            return True

        with patch(
            "src.youtube_consent._spawn_discovery_worker", side_effect=fake_spawn
        ):
            first = consent.start_approval(token, db_config=self.cfg)
            second = consent.start_approval(token, db_config=self.cfg)
            third = consent.start_approval(token, db_config=self.cfg)

        self.assertEqual(len(spawn_calls), 1)
        self.assertEqual(spawn_calls[0][1], True)
        self.assertEqual(first["status"], "processing")
        self.assertEqual(second["operation_id"], first["operation_id"])
        self.assertEqual(third["operation_id"], first["operation_id"])

        completed = consent.get_approval(token, db_config=self.cfg)
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["state"], "completed")
        self.assertTrue(completed["terminal"])
        self.assertFalse(completed["approval_required"])
        self.assertEqual(completed["operation_id"], first["operation_id"])
        stored = completed["response"]
        self.assertEqual(stored["answer"], final_payload["answer"])
        self.assertFalse(stored["approval_required"])
        self.assertNotIn("approval", stored)
        self.assertNotIn("approval", stored.get("discovery") or {})
        self.assertTrue(stored["evidence_found"])

    def test_declined_operation_never_runs_and_stays_cancelled(self):
        approval = self._create_approval()
        declined = consent.decline(approval["token"], db_config=self.cfg)
        self.assertEqual(declined["status"], "declined")
        self.assertEqual(declined["state"], "cancelled")
        self.assertTrue(declined["terminal"])

        with patch(
            "src.youtube_consent._spawn_discovery_worker"
        ) as spawn, patch("src.rag_engine.answer_question_with_rag") as engine:
            started = consent.start_approval(approval["token"], db_config=self.cfg)
            approved = consent.approve(approval["token"], db_config=self.cfg)

        spawn.assert_not_called()
        engine.assert_not_called()
        self.assertEqual(started["status"], "declined")
        self.assertEqual(approved["status"], "declined")

    def test_expired_operation_never_runs_and_reports_expired(self):
        approval = self._create_approval()
        connection = psycopg2.connect(**self.cfg, connect_timeout=5)
        try:
            with connection.cursor() as cur:
                cur.execute(
                    "UPDATE public.rag_discovery_approvals "
                    "SET expires_at = NOW() - INTERVAL '1 minute' WHERE id = %s",
                    (approval["id"],),
                )
            connection.commit()
        finally:
            connection.close()

        with patch(
            "src.youtube_consent._spawn_discovery_worker"
        ) as spawn, patch("src.rag_engine.answer_question_with_rag") as engine:
            started = consent.start_approval(approval["token"], db_config=self.cfg)

        spawn.assert_not_called()
        engine.assert_not_called()
        self.assertEqual(started["status"], "expired")
        self.assertEqual(started["state"], "expired")
        self.assertTrue(started["terminal"])

    def test_api_approval_endpoint_is_idempotent_and_maps_terminal_states(self):
        api_app = importlib.import_module("api.app")
        client = TestClient(api_app.app, raise_server_exceptions=False)

        running = self._create_approval()
        with patch(
            "src.youtube_consent.get_db_config", return_value=self.cfg
        ), patch(
            "src.youtube_consent._spawn_discovery_worker", return_value=True
        ) as spawn:
            first = client.post(
                "/api/rag/discovery/approve", json={"token": running["token"]}
            )
            second = client.post(
                "/api/rag/discovery/approve", json={"token": running["token"]}
            )
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(spawn.call_count, 1)
        first_body = first.json()["approval"]
        second_body = second.json()["approval"]
        self.assertEqual(first_body["operation_id"], second_body["operation_id"])
        self.assertEqual(first_body["status"], "processing")
        self.assertFalse(first_body["approval_required"])

        connection = psycopg2.connect(**self.cfg, connect_timeout=5)
        try:
            with connection.cursor() as cur:
                cur.execute(
                    "UPDATE public.rag_discovery_approvals "
                    "SET status='completed', completed_at=NOW() WHERE id=%s",
                    (running["id"],),
                )
            connection.commit()
        finally:
            connection.close()
        with patch("src.youtube_consent.get_db_config", return_value=self.cfg):
            completed_response = client.post(
                "/api/rag/discovery/approve", json={"token": running["token"]}
            )
        self.assertEqual(completed_response.status_code, 200)
        self.assertEqual(
            completed_response.json()["approval"]["state"], "completed"
        )

        declined = self._create_approval()
        consent.decline(declined["token"], db_config=self.cfg)
        with patch("src.youtube_consent.get_db_config", return_value=self.cfg):
            declined_response = client.post(
                "/api/rag/discovery/approve", json={"token": declined["token"]}
            )
        self.assertEqual(declined_response.status_code, 409)
        self.assertEqual(
            declined_response.json()["detail"]["code"], "approval_cancelled"
        )

        expired = self._create_approval()
        connection = psycopg2.connect(**self.cfg, connect_timeout=5)
        try:
            with connection.cursor() as cur:
                cur.execute(
                    "UPDATE public.rag_discovery_approvals "
                    "SET expires_at = NOW() - INTERVAL '1 minute' WHERE id = %s",
                    (expired["id"],),
                )
            connection.commit()
        finally:
            connection.close()
        with patch(
            "src.youtube_consent.get_db_config", return_value=self.cfg
        ), patch("src.youtube_consent._spawn_discovery_worker") as spawn_expired:
            expired_response = client.post(
                "/api/rag/discovery/approve", json={"token": expired["token"]}
            )
        spawn_expired.assert_not_called()
        self.assertEqual(expired_response.status_code, 410)
        self.assertEqual(
            expired_response.json()["detail"]["code"], "approval_expired"
        )

    def test_persisted_conversation_replay_limit_and_conflict(self):
        factory = self._connection_factory()
        created = chat_sessions.create_conversation(factory)
        conversation_id = uuid.UUID(created["conversation_id"])
        self.conversation_ids.append(str(conversation_id))
        request_id = uuid.uuid4()

        first = start_question(factory, conversation_id, request_id, "fp-1")
        self.assertIsNotNone(first.lease)
        completed = complete_question(
            first.lease, {"answer": "once", "sources": []}
        )
        self.assertEqual(completed["question_count"], 1)

        replay = start_question(factory, conversation_id, request_id, "fp-1")
        self.assertIsNone(replay.lease)
        self.assertEqual(replay.cached_response["answer"], "once")
        self.assertEqual(replay.cached_response["question_count"], 1)
        self.assertEqual(get_conversation(factory, conversation_id)["question_count"], 1)

        with self.assertRaises(IdempotencyConflict):
            start_question(factory, conversation_id, request_id, "fp-conflict")

        for index in range(3):
            started = start_question(
                factory, conversation_id, uuid.uuid4(), f"fp-extra-{index}"
            )
            complete_question(
                started.lease, {"answer": f"answer-{index}", "sources": []}
            )

        self.assertEqual(get_conversation(factory, conversation_id)["question_count"], 4)
        with self.assertRaises(ConversationLimitReached):
            start_question(factory, conversation_id, uuid.uuid4(), "fp-fifth")
        self.assertEqual(get_conversation(factory, conversation_id)["question_count"], 4)


if __name__ == "__main__":
    unittest.main()
