"""End-to-end acceptance test using a real public Arabic YouTube video.

What is real:
  * The public video ``7lCnSmQBrD4`` already present in the project's data.
  * Live YouTube caption acquisition through ``youtube_transcript_api``.
  * PostgreSQL persistence, deduplication, chunking, and retrieval.

What is mocked (clearly labelled):
  * Embeddings are deterministic vectors so the test does not depend on Ollama.
  * The answer LLM is a local fake HTTP response; the real Ollama service is not
    called.  This keeps citation assertions deterministic.
  * Cohere is disabled for this test (``allow_cohere=False``).  No Cohere API
    key is read and no Cohere request is made.
"""
import json
import os
import unittest
import uuid
from io import BytesIO
from unittest.mock import patch

import psycopg2

from src.public_transcript_pipeline import (
    get_acquisition_status,
    get_transcript_inspection,
    run_public_acquisition,
)
from src.query_router import RoutedQuery

TEST_DB = {
    "host": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_HOST", "127.0.0.1"),
    "port": int(os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_PORT", "5432")),
    "dbname": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_NAME", "egypt_news_rag_public_test"),
    "user": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_USER", "postgres"),
    "password": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_PASSWORD", "1234"),
}

REAL_VIDEO = {
    "video_id": "7lCnSmQBrD4",
    "channel_id": "UCGyS7uRX_tmdfAgf-4tsUlg",
    "channel_title": "eXtra news",
    "title": "الهلال الأحمر المصري يواصل استجابته لحادث حريق الوراق ويمد خدمات الدعم الإنساني والنفسي",
    "published_at": "2026-11-29T15:22:14+02:00",
    "original_url": "https://www.youtube.com/watch?v=7lCnSmQBrD4",
    "language": "ar",
}


def fake_embeddings(texts, model=None, batch_size=32):
    return [[0.01] * 8 for _ in texts]


class RealPublicVideoAcceptanceTests(unittest.TestCase):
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
            cur.execute("""
                SELECT column_name FROM information_schema.columns
                WHERE table_name='document_transcripts' AND column_name='acquisition_method'
            """)
            has_public_columns = cur.fetchone() is not None
        conn.close()
        if name != TEST_DB["dbname"] or not all(migration_state) or not has_public_columns:
            raise RuntimeError("Refusing non-disposable or unmigrated public-transcript test database")

    def query(self, sql, params=()):
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    def test_real_arabic_video_caption_is_stored_indexed_and_citable(self):
        """Real YouTube captions -> PostgreSQL -> RAG answer with timestamp citation."""
        result = run_public_acquisition(
            REAL_VIDEO["video_id"],
            db_config=TEST_DB,
            metadata_resolver=lambda _video_id: dict(REAL_VIDEO),
            allow_cohere=False,
            embedder=fake_embeddings,
            persist=True,
        )

        # The publisher route is not configured; the public YouTube caption route
        # must succeed.  A retryable network failure skips instead of failing CI.
        if result["status"] != "indexed":
            attempts = result.get("attempts") or []
            reasons = " | ".join(str(attempt.get("reason")) for attempt in attempts)
            if "retryable" in reasons.lower() or "HTTP" in reasons or "timed out" in reasons.lower():
                raise unittest.SkipTest(f"live YouTube captions unavailable: {reasons}")
            self.fail(f"real video acquisition failed: {result.get('error')} ({reasons})")

        self.assertIn(result["provenance"], {"youtube_auto_caption", "youtube_manual_caption"})
        self.assertEqual(result["language"], "ar")
        self.assertTrue(result["timestamps_available"])
        self.assertGreaterEqual(result["segment_count"], 1)
        self.assertGreaterEqual(result["chunks_indexed"], 1)
        self.assertTrue(result["rag_available"])
        self.assertFalse(result["audio_retained"])

        transcript_id = result["transcript_id"]
        source_document_id = result["source_document_id"]
        rows = self.query("""
            SELECT dt.permission_id, dt.provenance, dt.is_active, dt.timestamps_available,
                   dt.acquisition_method, dt.provider, dt.duration_ms,
                   (SELECT COUNT(*) FROM document_transcript_segments s WHERE s.transcript_id=dt.id),
                   (SELECT COUNT(*) FROM article_chunks ac
                    WHERE ac.transcript_id=dt.id AND ac.is_active AND ac.embedding IS NOT NULL)
            FROM document_transcripts dt
            WHERE dt.id=%s
        """, (transcript_id,))
        self.assertEqual(len(rows), 1)
        permission_id, provenance, active, timed, method, provider, duration, segments, chunks = rows[0]
        self.assertIsNone(permission_id)
        self.assertIn(provenance, {"youtube_auto_caption", "youtube_manual_caption"})
        self.assertTrue(active)
        self.assertTrue(timed)
        self.assertEqual(method, "youtube_caption")
        self.assertEqual(provider, "youtube_transcript_api")
        self.assertGreater(duration, 0)
        self.assertEqual(segments, result["segment_count"])
        self.assertEqual(chunks, result["chunks_indexed"])

        # Retrieval by the stored source document ID returns the timestamped chunks.
        by_source = self.query("""
            SELECT COUNT(*), MIN(ac.evidence_start_ms), MAX(ac.evidence_end_ms)
            FROM source_documents sd
            JOIN document_transcripts dt ON dt.source_document_id=sd.id AND dt.is_active
            JOIN article_chunks ac ON ac.transcript_id=dt.id AND ac.is_active
            WHERE sd.id=%s
        """, (source_document_id,))
        self.assertGreaterEqual(by_source[0][0], 1)
        self.assertIsNotNone(by_source[0][1])
        self.assertIsNotNone(by_source[0][2])

        status = get_acquisition_status(REAL_VIDEO["video_id"], db_config=TEST_DB)
        self.assertEqual(status["status"], "indexed")
        inspection = get_transcript_inspection(REAL_VIDEO["video_id"], db_config=TEST_DB)
        self.assertEqual(inspection["transcript_id"], transcript_id)
        self.assertTrue(inspection["rag_available"])
        self.assertGreaterEqual(len(inspection["segments"]), 1)

        # Re-running the same real video must reuse the active transcript.
        second = run_public_acquisition(
            REAL_VIDEO["video_id"],
            db_config=TEST_DB,
            metadata_resolver=lambda _video_id: dict(REAL_VIDEO),
            allow_cohere=False,
            embedder=fake_embeddings,
            persist=True,
        )
        self.assertEqual(second["status"], "indexed")
        self.assertEqual(second["transcript_id"], transcript_id)
        active_rows = self.query("""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE dt.is_active)
            FROM document_transcripts dt
            JOIN source_documents sd ON sd.id=dt.source_document_id
            WHERE sd.source_type='youtube' AND sd.source_item_id=%s
        """, (REAL_VIDEO["video_id"],))
        self.assertEqual(active_rows[0], (1, 1))

        # Full chatbot path with a deterministic mocked LLM.  The retrieved
        # context and citation fields are real; only the answer generation is fake.
        from src.rag_engine import (
            _GLOBAL_RAG_CACHE,
            _execute_answer_question_with_rag,
            hybrid_retrieve,
        )

        with patch("src.rag_engine.get_db_config", return_value=TEST_DB):
            retrieved = hybrid_retrieve(
                "الهلال الأحمر حريق الوراق", top_k=5, source_types=("youtube",)
            )
        self.assertTrue(
            any(row.get("source_id") == REAL_VIDEO["video_id"] for row in retrieved),
            "the real video was not retrieved by the RAG engine",
        )

        class MockResponse(BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()

        prompts = []

        def mock_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode("utf-8"))
            prompts.append(payload["messages"][1]["content"])
            answer = {"choices": [{"message": {"content": "وردت التفاصيل في الفيديو [1]."}}]}
            return MockResponse(json.dumps(answer, ensure_ascii=False).encode("utf-8"))

        _GLOBAL_RAG_CACHE.clear()
        with patch(
            "src.query_router.route_query",
            return_value=RoutedQuery(intent="news_search", original_query="الهلال الأحمر حريق الوراق"),
        ), patch("src.rag_engine.get_db_config", return_value=TEST_DB), patch(
            "src.rag_engine.get_rag_llm_config",
            return_value={"model": "mock", "base_url": "https://mock.invalid", "api_key": "test", "timeout": "1"},
        ), patch("src.rag_engine.urllib.request.urlopen", side_effect=mock_urlopen):
            answer = _execute_answer_question_with_rag(
                "ماذا قال الهلال الأحمر عن حريق الوراق؟",
                top_k=5,
                source_types=("youtube",),
            )

        sources = {source["canonical_url"]: source for source in answer["sources"]}
        self.assertIn(REAL_VIDEO["original_url"], sources)
        source = sources[REAL_VIDEO["original_url"]]
        self.assertEqual(source["source_type"], "youtube")
        self.assertEqual(source["source_id"], REAL_VIDEO["video_id"])
        self.assertIn(source["transcript_provenance"], {"youtube_auto_caption", "youtube_manual_caption"})
        self.assertIsNotNone(source["evidence_start_ms"])
        self.assertIsNotNone(source["evidence_end_ms"])
        self.assertTrue(source["timestamp_url"].startswith(REAL_VIDEO["original_url"] + "&t="))
        self.assertTrue(source["cited_in_answer"])
        self.assertTrue(prompts)
        self.assertIn("الهلال الأحمر", prompts[0])
        _GLOBAL_RAG_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
