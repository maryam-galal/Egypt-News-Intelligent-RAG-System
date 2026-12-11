"""Real-video acceptance for retrieval-first on-demand YouTube discovery.

Real in this test:
  * the public video ``AZ35RgiBq7Y`` and its live YouTube captions;
  * PostgreSQL persistence, chunking, embeddings (deterministic vectors), and
    hybrid retrieval in the disposable test database.

Mocked and clearly labelled:
  * the YouTube Data API search response (one real video, no API key/quota use);
  * the answer LLM HTTP response;
  * embeddings are deterministic vectors, not Ollama.
"""
import json
import os
import unittest
from io import BytesIO
from unittest.mock import patch

import psycopg2

from src.query_router import RoutedQuery
from src.rag_engine import _GLOBAL_RAG_CACHE, answer_question_with_rag
from src.youtube_on_demand_config import OnDemandDiscoveryConfig
from src.youtube_on_demand_discovery import (
    DiscoveryBatch,
    VideoCandidate,
    clear_discovery_cache,
)

TEST_DB = {
    "host": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_HOST", "127.0.0.1"),
    "port": int(os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_PORT", "5432")),
    "dbname": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_NAME", "egypt_news_rag_public_test"),
    "user": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_USER", "postgres"),
    "password": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_PASSWORD", "1234"),
}

VIDEO = {
    "video_id": "AZ35RgiBq7Y",
    "channel_id": "UCGyS7uRX_tmdfAgf-4tsUlg",
    "channel_title": "eXtra news",
    "title": (
        "القائم بأعمال سفارة فلسطين بالقاهرة لإكسترا نيوز: "
        "لا يوجد وقف حقيقي لإطلاق النار في قطاع غزة"
    ),
    "published_at": "2026-11-29T10:08:26+00:00",
    "original_url": "https://www.youtube.com/watch?v=AZ35RgiBq7Y",
    "language": "ar",
}

QUESTION = "ما موقف سفارة فلسطين بالقاهرة من وقف إطلاق النار في غزة؟"
BROAD_QUESTION = "ما حقيقة وقف إطلاق النار في غزة؟"


def fake_embeddings(texts, model=None, batch_size=32):
    return [[0.01] * 8 for _ in texts]


class MockResponse(BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class RealOnDemandVideoAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            conn = psycopg2.connect(**TEST_DB, connect_timeout=3)
        except psycopg2.OperationalError as exc:
            raise unittest.SkipTest(f"disposable PostgreSQL is not running: {exc}")
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            name = cur.fetchone()[0]
            cur.execute("""
                SELECT to_regclass('public.document_transcripts'),
                       to_regclass('public.document_transcript_segments'),
                       to_regclass('public.article_chunks'),
                       to_regclass('public.youtube_video_acquisitions'),
                       to_regclass('public.eligible_rag_articles')
            """)
            migration_state = cur.fetchone()
        conn.close()
        if name != TEST_DB["dbname"] or not all(migration_state):
            raise RuntimeError("Refusing non-disposable or unmigrated test database")

    def setUp(self):
        self._delete_video_rows()
        clear_discovery_cache()
        _GLOBAL_RAG_CACHE.clear()

    def tearDown(self):
        clear_discovery_cache()
        _GLOBAL_RAG_CACHE.clear()

    def _delete_video_rows(self):
        """Remove only this video's rows from the disposable database."""
        with psycopg2.connect(**TEST_DB) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM source_documents "
                    "WHERE source_type='youtube' AND source_item_id=%s",
                    (VIDEO["video_id"],),
                )
                source_ids = [row[0] for row in cur.fetchall()]
                if not source_ids:
                    cur.execute(
                        "DELETE FROM youtube_video_acquisitions WHERE video_id=%s",
                        (VIDEO["video_id"],),
                    )
                    cur.execute(
                        "DELETE FROM youtube_acquisition_attempts WHERE video_id=%s",
                        (VIDEO["video_id"],),
                    )
                    conn.commit()
                    return
                cur.execute(
                    "SELECT id FROM document_transcripts WHERE source_document_id = ANY(%s)",
                    (source_ids,),
                )
                transcript_ids = [row[0] for row in cur.fetchall()]
                cur.execute(
                    "SELECT id FROM analyzed_articles WHERE source_document_id = ANY(%s)",
                    (source_ids,),
                )
                article_ids = [row[0] for row in cur.fetchall()]
                if article_ids:
                    for table in (
                        "article_entities",
                        "article_events",
                        "article_issues",
                        "country_impact_assessments",
                        "high_impact_alerts",
                        "story_cluster_articles",
                    ):
                        cur.execute(
                            f"DELETE FROM {table} WHERE article_id = ANY(%s)",
                            (article_ids,),
                        )
                    cur.execute(
                        "DELETE FROM article_chunks WHERE article_id = ANY(%s)",
                        (article_ids,),
                    )
                if transcript_ids:
                    cur.execute(
                        "DELETE FROM article_chunks WHERE transcript_id = ANY(%s)",
                        (transcript_ids,),
                    )
                    cur.execute(
                        "DELETE FROM document_transcript_segments WHERE transcript_id = ANY(%s)",
                        (transcript_ids,),
                    )
                cur.execute(
                    "DELETE FROM youtube_video_acquisitions WHERE video_id=%s",
                    (VIDEO["video_id"],),
                )
                cur.execute(
                    "DELETE FROM youtube_acquisition_attempts WHERE video_id=%s",
                    (VIDEO["video_id"],),
                )
                if transcript_ids:
                    cur.execute(
                        "DELETE FROM document_transcripts WHERE id = ANY(%s)",
                        (transcript_ids,),
                    )
                if article_ids:
                    cur.execute(
                        "DELETE FROM analyzed_articles WHERE id = ANY(%s)",
                        (article_ids,),
                    )
                cur.execute(
                    "DELETE FROM document_permissions WHERE source_document_id = ANY(%s)",
                    (source_ids,),
                )
                cur.execute(
                    "DELETE FROM source_documents WHERE id = ANY(%s)",
                    (source_ids,),
                )
            conn.commit()

    def _count_video_rows(self):
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM source_documents "
                "WHERE source_type='youtube' AND source_item_id=%s",
                (VIDEO["video_id"],),
            )
            return cur.fetchone()[0]

    def _mock_llm(self, prompts):
        def mock_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode("utf-8"))
            prompts.append(payload["messages"][1]["content"])
            answer = {
                "choices": [{
                    "message": {
                        "content": (
                            "لا يوجد وقف حقيقي لإطلاق النار في غزة، "
                            "والاستهدافات مستمرة داخل القطاع [1]."
                        )
                    }
                }]
            }
            return MockResponse(json.dumps(answer, ensure_ascii=False).encode("utf-8"))
        return mock_urlopen

    def test_embassy_question_without_evidence_is_honest_no_answer(self):
        prompts = []
        config = OnDemandDiscoveryConfig(enabled=False)
        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=QUESTION),
        ), patch(
            "src.rag_engine.get_db_config", return_value=TEST_DB,
        ), patch(
            "src.rag_engine.embed_texts_ollama", side_effect=fake_embeddings,
        ), patch(
            "src.rag_engine.get_rag_llm_config",
            return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "t", "timeout": "1"},
        ), patch(
            "src.rag_engine.urllib.request.urlopen", side_effect=self._mock_llm(prompts),
        ):
            result = answer_question_with_rag(QUESTION, top_k=5, discovery_config=config)

        self.assertEqual(result["sources"], [])
        self.assertEqual(result["cited_indices"], [])
        self.assertIn("لم أجد دليلًا كافيًا", result["answer"])
        self.assertFalse(result["discovery"]["used"])
        self.assertFalse(result["discovery"]["enabled"])
        self.assertEqual(prompts, [], "the answer LLM must not be called without evidence")
        self.assertEqual(self._count_video_rows(), 0)

    def test_discovery_acquires_real_captions_then_answers_with_timestamp(self):
        prompts = []
        candidate = VideoCandidate(
            video_id=VIDEO["video_id"],
            title=VIDEO["title"],
            description="تقرير عن سفارة فلسطين في القاهرة ووقف إطلاق النار في غزة",
            channel_id=VIDEO["channel_id"],
            channel_title=VIDEO["channel_title"],
            published_at=VIDEO["published_at"],
            original_url=VIDEO["original_url"],
            query=BROAD_QUESTION,
            discovery_source="mocked_youtube_data_api",
        )
        batch = DiscoveryBatch(queries=[BROAD_QUESTION], candidates=[candidate], api_used=True)
        config = OnDemandDiscoveryConfig(
            enabled=True,
            max_queries=1,
            max_results_per_query=10,
            max_candidates=5,
            max_acquisitions=1,
            metadata_cache_fallback=False,
            allow_cohere=False,
        )

        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=BROAD_QUESTION),
        ), patch(
            "src.rag_engine.get_db_config", return_value=TEST_DB,
        ), patch(
            "src.rag_engine.embed_texts_ollama", side_effect=fake_embeddings,
        ), patch(
            "src.rag_engine.get_rag_llm_config",
            return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "t", "timeout": "1"},
        ), patch(
            "src.rag_engine.urllib.request.urlopen", side_effect=self._mock_llm(prompts),
        ), patch(
            "src.youtube_on_demand_discovery.discover_candidates",
            return_value=batch,
        ):
            result = answer_question_with_rag(
                BROAD_QUESTION,
                top_k=5,
                discovery_config=config,
                discovery_approved=True,
                # This acceptance test isolates the YouTube acquisition path;
                # newspaper discovery is covered by its own unit tests.
                newspaper_discovery=False,
            )

        self.assertTrue(result["discovery"]["used"])
        self.assertTrue(result["discovery"]["evidence_after_discovery"])
        self.assertEqual(result["discovery"]["selected"], [VIDEO["video_id"]])
        acquired = result["discovery"]["acquired"]
        self.assertEqual(len(acquired), 1)
        self.assertEqual(acquired[0]["video_id"], VIDEO["video_id"])
        self.assertEqual(acquired[0]["status"], "indexed")
        self.assertFalse(acquired[0]["reused"])
        self.assertTrue(acquired[0]["rag_available"])

        sources = result["sources"]
        self.assertEqual(len(sources), 1)
        source = sources[0]
        self.assertEqual(source["source_type"], "youtube")
        self.assertEqual(source["source_id"], VIDEO["video_id"])
        self.assertIn(
            source["transcript_provenance"],
            {"youtube_auto_caption", "youtube_manual_caption"},
        )
        self.assertIsNotNone(source["evidence_start_ms"])
        self.assertIsNotNone(source["evidence_end_ms"])
        self.assertTrue(source["timestamp_url"].startswith(VIDEO["original_url"] + "&t="))
        self.assertTrue(source["cited_in_answer"])
        self.assertNotIn(VIDEO["title"], source["supporting_quote"])
        self.assertIn("غزة", source["supporting_quote"])
        self.assertNotIn(VIDEO["title"], result["answer"])
        self.assertTrue(prompts)
        self.assertNotIn(VIDEO["title"], prompts[0])
        self.assertNotIn(candidate.description, prompts[0])
        self.assertIn("وقف إطلاق النار", prompts[0])
        self.assertEqual(result["suggested_videos"], [])

        # The metadata title names the embassy, but the transcript itself does
        # not. A question about the embassy's stance must stay unanswered rather
        # than borrowing the title or description as evidence.
        embassy_prompts = []
        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=QUESTION),
        ), patch(
            "src.rag_engine.get_db_config", return_value=TEST_DB,
        ), patch(
            "src.rag_engine.embed_texts_ollama", side_effect=fake_embeddings,
        ), patch(
            "src.rag_engine.get_rag_llm_config",
            return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "t", "timeout": "1"},
        ), patch(
            "src.rag_engine.urllib.request.urlopen", side_effect=self._mock_llm(embassy_prompts),
        ):
            embassy = answer_question_with_rag(
                QUESTION,
                top_k=5,
                discovery_config=OnDemandDiscoveryConfig(enabled=False),
            )
        self.assertEqual(embassy["sources"], [])
        self.assertEqual(embassy["evidence_assessment"]["reason"], "insufficient_institution_coverage")
        self.assertEqual(embassy_prompts, [])

        # A second question on the same evidence must reuse the indexed
        # transcript and skip discovery entirely.
        prompts.clear()
        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query=BROAD_QUESTION),
        ), patch(
            "src.rag_engine.get_db_config", return_value=TEST_DB,
        ), patch(
            "src.rag_engine.embed_texts_ollama", side_effect=fake_embeddings,
        ), patch(
            "src.rag_engine.get_rag_llm_config",
            return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "t", "timeout": "1"},
        ), patch(
            "src.rag_engine.urllib.request.urlopen", side_effect=self._mock_llm(prompts),
        ), patch(
            "src.youtube_on_demand_discovery.discover_candidates",
            side_effect=AssertionError("discovery must not run when evidence is sufficient"),
        ):
            second = answer_question_with_rag(BROAD_QUESTION, top_k=5, discovery_config=config)

        self.assertFalse(second["discovery"]["used"])
        self.assertEqual(second["discovery"]["reason"], "sufficient")
        self.assertEqual(len(second["sources"]), 1)
        self.assertEqual(second["sources"][0]["source_id"], VIDEO["video_id"])

        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE dt.is_active) "
                "FROM document_transcripts dt "
                "JOIN source_documents sd ON sd.id=dt.source_document_id "
                "WHERE sd.source_type='youtube' AND sd.source_item_id=%s",
                (VIDEO["video_id"],),
            )
            self.assertEqual(cur.fetchone(), (1, 1))


if __name__ == "__main__":
    unittest.main()
