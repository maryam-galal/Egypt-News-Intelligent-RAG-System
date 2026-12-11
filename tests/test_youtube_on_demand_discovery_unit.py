"""Unit tests for bounded on-demand YouTube discovery."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.youtube_on_demand_config import OnDemandDiscoveryConfig
from src.youtube_on_demand_discovery import (
    VideoCandidate,
    build_discovery_queries,
    describe_discovery_queries,
    discover_and_acquire,
    discover_candidates,
    rank_candidates,
    select_candidates,
    should_attempt_discovery,
)
from src.rag_evidence_assessment import extract_question_terms

QUESTION = "ما موقف سفارة فلسطين بالقاهرة من وقف إطلاق النار في غزة؟"


def candidate(video_id, title, *, score=0.6, channel_id="UC-test", published="2026-11-29T10:00:00+00:00"):
    return VideoCandidate(
        video_id=video_id,
        title=title,
        channel_id=channel_id,
        channel_title="eXtra news",
        published_at=published,
        original_url=f"https://www.youtube.com/watch?v={video_id}",
        final_score=score,
    )


class FakeClient:
    def __init__(self, items):
        self.items = items
        self.request_count = 0
        self.calls = []

    def request(self, endpoint, params):
        self.calls.append((endpoint, dict(params)))
        self.request_count += 1
        return {"items": self.items}


def api_item(video_id, title, description=""):
    return {
        "id": {"videoId": video_id},
        "snippet": {
            "title": title,
            "description": description,
            "publishedAt": "2026-11-29T10:00:00Z",
            "channelId": "UC-test",
            "channelTitle": "eXtra news",
        },
    }


class ConfigTests(unittest.TestCase):
    def test_discovery_is_disabled_by_default(self):
        config = OnDemandDiscoveryConfig.from_env({})
        self.assertFalse(config.enabled)
        self.assertFalse(config.acquisition_enabled)
        self.assertEqual(config.max_queries, 2)
        self.assertEqual(config.max_results_per_query, 10)
        self.assertEqual(config.max_candidates, 10)
        self.assertEqual(config.max_acquisitions, 2)

    def test_env_can_enable_and_bound_discovery(self):
        config = OnDemandDiscoveryConfig.from_env({
            "YOUTUBE_ON_DEMAND_ENABLED": "true",
            "YOUTUBE_DISCOVERY_MAX_QUERIES": "3",
            "YOUTUBE_DISCOVERY_MAX_ACQUISITIONS": "1",
            "YOUTUBE_DISCOVERY_ALLOW_COHERE": "false",
        })
        self.assertTrue(config.enabled)
        self.assertEqual(config.max_queries, 3)
        self.assertEqual(config.max_acquisitions, 1)
        self.assertFalse(config.allow_cohere)


class QueryAndGateTests(unittest.TestCase):
    def test_queries_are_bounded_and_clean(self):
        terms = extract_question_terms(QUESTION)
        queries = build_discovery_queries(QUESTION, terms=terms, max_queries=2)
        self.assertLessEqual(len(queries), 2)
        self.assertTrue(queries)
        for query in queries:
            self.assertNotIn("؟", query)
            self.assertNotIn("?", query)

    def test_governorate_only_question_searches_governorate_news(self):
        question = "ما آخر أخبار محافظة المنوفية؟"
        diagnostics = describe_discovery_queries(question, max_queries=3)
        self.assertEqual(diagnostics["location"], "المنوفية")
        self.assertEqual(diagnostics["topic"], "")
        queries = build_discovery_queries(question, max_queries=3)
        self.assertEqual(queries[0], "آخر أخبار المنوفية")
        self.assertIn("أخبار محافظة المنوفية", queries)
        self.assertNotIn(question.rstrip("؟"), queries)

    def test_domain_question_uses_egypt_scope_without_bare_country_query(self):
        question = "ما آخر أخبار الصحة في مصر؟"
        diagnostics = describe_discovery_queries(question, max_queries=6)
        self.assertEqual(diagnostics["domain"], "health")
        queries = build_discovery_queries(question, max_queries=6)
        self.assertEqual(queries[0], "أخبار الصحة في مصر")
        self.assertNotIn("مصر", queries)
        self.assertNotIn("مصر آخر الأخبار", queries)
        self.assertNotIn("آخر أخبار مصر في مصر", queries)

    def test_institutional_address_is_not_a_governorate_query(self):
        diagnostics = describe_discovery_queries(QUESTION, max_queries=6)
        self.assertEqual(diagnostics["location"], "")
        queries = build_discovery_queries(QUESTION, max_queries=6)
        self.assertFalse(any(query.startswith("آخر أخبار القاهرة") for query in queries))
        # The embassy remains the subject; Cairo is only its address.
        self.assertIn("سفارة فلسطين", queries[0])

    def test_fuel_price_question_uses_price_queries(self):
        question = "ما أسعار البنزين والسولار في مصر حاليًا؟"
        diagnostics = describe_discovery_queries(question, max_queries=4)
        reasons = [item["reason"] for item in diagnostics["queries"]]
        self.assertEqual(reasons[0], "fuel_price_egypt")
        self.assertIn("fuel_price_update", reasons)
        queries = build_discovery_queries(question, max_queries=4)
        self.assertEqual(queries[0], "أسعار البنزين والسولار في مصر")

    def test_weather_question_uses_forecast_queries(self):
        question = "ما توقعات الطقس في مصر اليوم؟"
        diagnostics = describe_discovery_queries(question, max_queries=3)
        reasons = [item["reason"] for item in diagnostics["queries"]]
        self.assertEqual(reasons[0], "weather_egypt_today")
        queries = build_discovery_queries(question, max_queries=3)
        self.assertEqual(queries[0], "حالة الطقس في مصر اليوم")
        self.assertIn("توقعات الطقس في مصر", queries)

    def test_identity_question_does_not_force_egypt_suffix(self):
        question = "من هو حسام حسن؟"
        queries = build_discovery_queries(question, max_queries=2)
        self.assertEqual(queries[0], "حسام حسن")
        self.assertFalse(any("مصر" in query for query in queries))

    def test_diagnostics_expose_plan_reasons_without_secrets(self):
        diagnostics = describe_discovery_queries(QUESTION, max_queries=2)
        self.assertEqual(diagnostics["query_count"], 2)
        for item in diagnostics["queries"]:
            self.assertTrue(item["query"])
            self.assertTrue(item["reason"])
        serialized = str(diagnostics).lower()
        for secret_word in ("api_key", "apikey", "secret", "token", "password"):
            self.assertNotIn(secret_word, serialized)

    def test_discovery_requires_enabled_specific_news_question(self):
        terms = extract_question_terms(QUESTION)
        allowed, reason = should_attempt_discovery(
            config=OnDemandDiscoveryConfig(enabled=False),
            source_types=None,
            intent="news_search",
            terms=terms,
        )
        self.assertFalse(allowed)
        self.assertEqual(reason, "disabled")

        allowed, reason = should_attempt_discovery(
            config=OnDemandDiscoveryConfig(enabled=True),
            source_types=("newspaper",),
            intent="news_search",
            terms=terms,
        )
        self.assertFalse(allowed)
        self.assertEqual(reason, "source_filter")

        allowed, _ = should_attempt_discovery(
            config=OnDemandDiscoveryConfig(enabled=True),
            source_types=None,
            intent="news_search",
            terms=terms,
        )
        self.assertTrue(allowed)


class GoldCandidateRankingTests(unittest.TestCase):
    GOLD_QUESTION = "ما هى اسعار الدهب اليوم"

    def test_gold_question_prefers_explicit_report_over_vlog(self):
        report = candidate(
            "vid-report",
            "أسعار الذهب اليوم في مصر عيار 21 | سعر الدهب عيار ٢١ اليوم",
            published="2026-12-07T10:00:00+00:00",
        )
        vlog = candidate(
            "vid-vlog",
            "اشتريت 5 جرام دهب مستعمل.. تجربتي في شراء الذهب",
            published="2026-12-07T11:00:00+00:00",
        )
        keyword_only = candidate(
            "vid-keyword",
            "الذهب في مصر.. ماذا يحدث في السوق؟",
            published="2026-12-07T12:00:00+00:00",
        )
        with patch(
            "src.youtube_on_demand_discovery._channel_reliability",
            return_value={"UC-test": 0.5},
        ):
            ranked = rank_candidates(
                self.GOLD_QUESTION,
                [vlog, keyword_only, report],
                config=OnDemandDiscoveryConfig(enabled=True),
            )
        by_id = {item.video_id: item for item in ranked}
        self.assertEqual(ranked[0].video_id, "vid-report")
        self.assertTrue(by_id["vid-report"].gold_question)
        self.assertGreater(
            by_id["vid-report"].gold_reporting_score,
            by_id["vid-vlog"].gold_reporting_score,
        )
        self.assertTrue(by_id["vid-vlog"].gold_vlog_penalty)
        self.assertGreater(
            by_id["vid-report"].final_score,
            by_id["vid-keyword"].final_score,
        )

    def test_gold_selection_drops_keyword_only_and_vlog_candidates(self):
        report = candidate("vid-report", "سعر الذهب عيار 21 اليوم في مصر")
        keyword_only = candidate("vid-keyword", "الذهب في مصر.. ماذا يحدث في السوق؟")
        vlog = candidate("vid-vlog", "اشتريت 5 جرام دهب مستعمل")
        with patch(
            "src.youtube_on_demand_discovery._channel_reliability",
            return_value={"UC-test": 0.6},
        ), patch(
            "src.youtube_on_demand_discovery.get_video_knowledge_states",
            return_value={},
        ):
            ranked = rank_candidates(
                self.GOLD_QUESTION,
                [keyword_only, vlog, report],
                config=OnDemandDiscoveryConfig(enabled=True, max_acquisitions=1),
            )
            selection = select_candidates(
                ranked,
                config=OnDemandDiscoveryConfig(enabled=True, max_acquisitions=1),
            )
        selected_ids = [item.video_id for item in selection["selected"]]
        self.assertEqual(selected_ids, ["vid-report"])
        skipped = {item["video_id"]: item["reason"] for item in selection["skipped"]}
        self.assertEqual(skipped.get("vid-keyword"), "not_gold_price_report")
        self.assertEqual(skipped.get("vid-vlog"), "not_gold_price_report")

    def test_non_gold_question_keeps_generic_ranking(self):
        generic = candidate("vid-news", "اخبار مصر اليوم وارتفاع البنزين")
        with patch(
            "src.youtube_on_demand_discovery._channel_reliability",
            return_value={"UC-test": 0.8},
        ):
            ranked = rank_candidates(
                "ماذا حدث في مصر اليوم؟",
                [generic],
                config=OnDemandDiscoveryConfig(enabled=True),
            )
        self.assertEqual(ranked[0].video_id, "vid-news")
        self.assertFalse(ranked[0].gold_question)
        self.assertEqual(ranked[0].gold_reporting_score, 0.0)


class DiscoveryAndSelectionTests(unittest.TestCase):
    def test_discovery_disabled_makes_no_api_call(self):
        client = FakeClient([])
        result = discover_and_acquire(
            QUESTION,
            config=OnDemandDiscoveryConfig(enabled=False),
            client=client,
        )
        self.assertFalse(result["used"])
        self.assertEqual(result["reason"], "disabled")
        self.assertEqual(client.calls, [])

    def test_discovery_dedupes_and_ranks_candidates(self):
        client = FakeClient([
            api_item("vid-embassy", "سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة"),
            api_item("vid-embassy", "سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة"),
            api_item("vid-fire", "حريق مصنع بالقاهرة"),
        ])
        with tempfile.TemporaryDirectory() as tmp, patch(
            "src.youtube_on_demand_discovery._channel_reliability",
            return_value={"UC-test": 0.9},
        ):
            batch = discover_candidates(
                QUESTION,
                config=OnDemandDiscoveryConfig(
                    enabled=True,
                    max_queries=1,
                    max_results_per_query=10,
                    metadata_cache_fallback=False,
                ),
                client=client,
                cache_dir=Path(tmp),
            )
        self.assertEqual(len(batch.candidates), 2)
        ranked = rank_candidates(
            QUESTION,
            batch.candidates,
            config=OnDemandDiscoveryConfig(enabled=True, metadata_cache_fallback=False),
            embedder=None,
        )
        self.assertEqual(ranked[0].video_id, "vid-embassy")
        self.assertGreater(ranked[0].lexical_score, ranked[1].lexical_score)

    def test_selection_reuses_indexed_skips_cooldown_and_bounds_acquisitions(self):
        candidates = [
            candidate("vid-indexed", "سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة"),
            candidate("vid-cooldown", "سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة"),
            candidate("vid-new", "سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة"),
        ]
        states = {
            "vid-indexed": {
                "already_indexed": True,
                "transcript_id": 10,
                "source_document_id": 20,
                "article_id": 30,
                "retry": {"allowed": False, "reason": "already_indexed", "next_retry_at": None},
            },
            "vid-cooldown": {
                "already_indexed": False,
                "acquisition_status": "rejected",
                "retry": {
                    "allowed": False,
                    "reason": "cooldown",
                    "next_retry_at": "2026-12-03T00:00:00+00:00",
                },
            },
            "vid-new": {
                "already_indexed": False,
                "retry": {"allowed": True, "reason": "no_prior_attempt", "next_retry_at": None},
            },
        }
        config = OnDemandDiscoveryConfig(
            enabled=True,
            max_candidates=10,
            max_acquisitions=1,
            min_relevance=0.1,
        )
        with patch(
            "src.youtube_on_demand_discovery.get_video_knowledge_states",
            return_value=states,
        ):
            result = select_candidates(candidates, config=config)
        selected_ids = [item.video_id for item in result["selected"]]
        self.assertIn("vid-indexed", selected_ids)
        self.assertIn("vid-new", selected_ids)
        self.assertNotIn("vid-cooldown", selected_ids)
        self.assertEqual(len([v for v in selected_ids if v != "vid-indexed"]), 1)
        reasons = {item["video_id"]: item["reason"] for item in result["skipped"]}
        self.assertEqual(reasons["vid-cooldown"], "cooldown")

    def test_candidate_pool_is_bounded(self):
        items = [
            api_item(
                f"vid-{index}",
                f"سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة {index}",
            )
            for index in range(15)
        ]
        client = FakeClient(items)
        with tempfile.TemporaryDirectory() as tmp, patch(
            "src.youtube_on_demand_discovery._channel_reliability",
            return_value={"UC-test": 0.9},
        ), patch(
            "src.youtube_on_demand_discovery.get_video_knowledge_states",
            return_value={},
        ):
            result = discover_and_acquire(
                QUESTION,
                config=OnDemandDiscoveryConfig(
                    enabled=True,
                    max_queries=1,
                    max_results_per_query=20,
                    max_candidates=5,
                    max_acquisitions=0,
                    metadata_cache_fallback=False,
                    max_suggestions=10,
                ),
                client=client,
                cache_dir=Path(tmp),
            )
        self.assertEqual(result["candidates"], 5)
        self.assertLessEqual(len(result["selected"]), 5)
        self.assertLessEqual(len(result["suggestions"]), 5)

    def test_acquire_flow_keeps_suggestions_separate_from_selected_evidence(self):
        client = FakeClient([
            api_item("vid-embassy", "سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة"),
            api_item("vid-other", "القائم بأعمال سفارة فلسطين يتحدث عن غزة"),
        ])
        selected = [candidate("vid-embassy", "سفارة فلسطين بالقاهرة ووقف إطلاق النار في غزة")]

        def acquirer(item):
            return {
                "video_id": item.video_id,
                "status": "indexed",
                "rag_available": True,
                "transcript_id": 1,
                "source_document_id": 2,
                "article_id": 3,
                "error": "",
            }

        with tempfile.TemporaryDirectory() as tmp, patch(
            "src.youtube_on_demand_discovery._channel_reliability",
            return_value={"UC-test": 0.9},
        ), patch(
            "src.youtube_on_demand_discovery.select_candidates",
            return_value={"selected": selected, "skipped": [], "states": {}},
        ):
            result = discover_and_acquire(
                QUESTION,
                config=OnDemandDiscoveryConfig(
                    enabled=True,
                    max_queries=1,
                    max_candidates=5,
                    max_acquisitions=1,
                    metadata_cache_fallback=False,
                    max_suggestions=5,
                ),
                client=client,
                acquirer=acquirer,
                cache_dir=Path(tmp),
            )
        self.assertTrue(result["used"])
        self.assertEqual(result["acquired"][0]["video_id"], "vid-embassy")
        self.assertEqual(result["acquired"][0]["status"], "indexed")
        suggestion_ids = [item["video_id"] for item in result["suggestions"]]
        self.assertNotIn("vid-embassy", suggestion_ids)
        self.assertIn("vid-other", suggestion_ids)
        for suggestion in result["suggestions"]:
            self.assertTrue(suggestion["metadata_only"])
            self.assertEqual(suggestion["reason"], "metadata_only")


if __name__ == "__main__":
    unittest.main()
