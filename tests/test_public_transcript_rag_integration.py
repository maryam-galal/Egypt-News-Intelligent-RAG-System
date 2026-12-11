"""Disposable-PostgreSQL integration tests for public transcript storage and RAG.

These tests never read the application .env and refuse to run against any
database whose name is not explicitly the public-transcript test database.
"""
import json
import os
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO
from unittest.mock import patch

import psycopg2

from src.public_transcript_pipeline import (
    get_acquisition_status,
    get_transcript_inspection,
    persist_public_transcript,
    record_acquisition_failure,
)


TEST_DB = {
    "host": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_HOST", "127.0.0.1"),
    "port": int(os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_PORT", "5432")),
    "dbname": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_NAME", "egypt_news_rag_public_test"),
    "user": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_USER", "postgres"),
    "password": os.environ.get("PUBLIC_TRANSCRIPT_TEST_DB_PASSWORD", "1234"),
}


# Fixture rows are identified by synthetic suffixes ("pubtest-..." and
# "https://paper.example.invalid/pubtest-..."). These statements remove
# them in FK-safe order.
PUBTEST_CLEANUP_SQL = """
DELETE FROM article_chunks WHERE article_id IN (SELECT id FROM analyzed_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%');
DELETE FROM article_entities WHERE article_id IN (SELECT id FROM analyzed_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%');
DELETE FROM article_events WHERE article_id IN (SELECT id FROM analyzed_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%');
DELETE FROM article_issues WHERE article_id IN (SELECT id FROM analyzed_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%');
DELETE FROM country_impact_assessments WHERE article_id IN (SELECT id FROM analyzed_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%');
DELETE FROM high_impact_alerts WHERE article_id IN (SELECT id FROM analyzed_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%') OR canonical_url LIKE 'https://paper.example.invalid/pubtest-%';
DELETE FROM story_cluster_articles WHERE article_id IN (SELECT id FROM analyzed_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%') OR canonical_url LIKE 'https://paper.example.invalid/pubtest-%';
DELETE FROM eligible_gold_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%';
DELETE FROM eligible_rag_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%';
DELETE FROM analyzed_articles WHERE canonical_url LIKE 'https://paper.example.invalid/pubtest-%';
DELETE FROM article_chunks WHERE transcript_id IN (SELECT id FROM document_transcripts WHERE source_document_id IN (SELECT id FROM source_documents WHERE source_item_id LIKE 'pubtest-%'));
DELETE FROM document_transcript_segments WHERE transcript_id IN (SELECT id FROM document_transcripts WHERE source_document_id IN (SELECT id FROM source_documents WHERE source_item_id LIKE 'pubtest-%'));
DELETE FROM youtube_video_acquisitions WHERE video_id LIKE 'pubtest-%';
DELETE FROM document_transcripts WHERE source_document_id IN (SELECT id FROM source_documents WHERE source_item_id LIKE 'pubtest-%');
DELETE FROM document_permissions WHERE source_document_id IN (SELECT id FROM source_documents WHERE source_item_id LIKE 'pubtest-%');
DELETE FROM youtube_transcript_staging WHERE source_document_id IN (SELECT id FROM source_documents WHERE source_item_id LIKE 'pubtest-%');
DELETE FROM source_documents WHERE source_item_id LIKE 'pubtest-%';
DELETE FROM youtube_acquisition_attempts WHERE video_id LIKE 'pubtest-%';
DELETE FROM youtube_acquisition_events WHERE video_id LIKE 'pubtest-%';
DELETE FROM youtube_transcript_staging WHERE video_id LIKE 'pubtest-%';
DELETE FROM youtube_video_acquisitions WHERE video_id LIKE 'pubtest-%';
"""


def fake_embeddings(texts, model=None, batch_size=32):
    return [[0.01] * 8 for _ in texts]


def video_row(suffix):
    video_id = f"pubtest-{suffix}"
    return {
        "video_id": video_id,
        "channel_id": f"pubtest-channel-{suffix}",
        "channel_title": "قناة اختبار النص العام",
        "title": f"اختبار النص العام {suffix}",
        # Keep the fixture inside the adaptive 7-day retrieval window. A fixed
        # date silently falls outside the window as the clock advances.
        "published_at": (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
        "original_url": f"https://www.youtube.com/watch?v={video_id}",
        "language": "ar",
    }


def transcript_payload(video, marker, *, segment_count=2, provenance="youtube_manual_caption"):
    segments = []
    for index in range(segment_count):
        segments.append({
            "sequence": index,
            "start_ms": 1000 + index * 4000,
            "end_ms": 5000 + index * 4000,
            "text": f"{marker} تفاصيل المقطع رقم {index + 1}",
            "speaker_label": None,
            "discourse_role": "unknown",
        })
    return {
        "text": "\n".join(segment["text"] for segment in segments),
        "language": "ar",
        "provenance": provenance,
        "segments": segments,
        "method": "youtube_caption",
        "provider": "youtube_transcript_api",
        "source_url": video["original_url"],
        "timestamps_available": True,
        "metadata": {"caption_language": "ar", "caption_kind": "manual"},
    }


class PublicTranscriptRagIntegrationTests(unittest.TestCase):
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

    def persist(self, video, payload, **kwargs):
        return persist_public_transcript(
            video,
            payload,
            db_config=TEST_DB,
            embedder=fake_embeddings,
            **kwargs,
        )

    def query(self, sql, params=()):
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()

    def cleanup_pubtest_rows(self):
        # The tests share one disposable database. Remove the synthetic
        # "pubtest" rows they create so each test starts from a clean
        # state; otherwise leftover rows change retrieval ranking and
        # make order-dependent failures.
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute(PUBTEST_CLEANUP_SQL)

    def tearDown(self):
        self.cleanup_pubtest_rows()

    def test_persist_creates_transcript_segments_chunks_and_rag_status(self):
        suffix = uuid.uuid4().hex[:10]
        video = video_row(suffix)
        payload = transcript_payload(video, f"PUBTEST{suffix.upper()}")
        stored = self.persist(video, payload)

        self.assertEqual(stored["segment_count"], 2)
        self.assertEqual(stored["chunks_indexed"], 2)
        self.assertEqual(stored["embedded_chunks"], 2)
        self.assertTrue(stored["rag_available"])
        self.assertEqual(stored["provenance"], "youtube_manual_caption")

        rows = self.query("""
            SELECT dt.id, dt.permission_id, dt.provenance, dt.is_active,
                   dt.timestamps_available, dt.acquisition_method, dt.provider, dt.duration_ms,
                   sd.id
            FROM document_transcripts dt
            JOIN source_documents sd ON sd.id = dt.source_document_id
            WHERE sd.source_item_id = %s
        """, (video["video_id"],))
        self.assertEqual(len(rows), 1)
        transcript_id, permission_id, provenance, active, timed, method, provider, duration, source_id = rows[0]
        self.assertIsNone(permission_id)
        self.assertEqual(provenance, "youtube_manual_caption")
        self.assertTrue(active)
        self.assertTrue(timed)
        self.assertEqual(method, "youtube_caption")
        self.assertEqual(provider, "youtube_transcript_api")
        self.assertEqual(duration, 9000)
        self.assertEqual(source_id, stored["source_document_id"])

        segments = self.query(
            "SELECT COUNT(*) FROM document_transcript_segments WHERE transcript_id=%s",
            (transcript_id,),
        )
        self.assertEqual(segments[0][0], 2)

        chunks = self.query("""
            SELECT chunk_index, chunk_type, transcript_id, evidence_start_ms, evidence_end_ms,
                   embedding IS NOT NULL, is_active
            FROM article_chunks WHERE article_id=%s ORDER BY chunk_index
        """, (stored["article_id"],))
        self.assertEqual([row[0] for row in chunks], [100, 101])
        self.assertTrue(all(row[1] == "transcript_evidence" for row in chunks))
        self.assertTrue(all(row[2] == transcript_id for row in chunks))
        self.assertEqual([row[3] for row in chunks], [1000, 5000])
        self.assertEqual([row[4] for row in chunks], [5000, 9000])
        self.assertTrue(all(row[5] and row[6] for row in chunks))

        acquisition = self.query("""
            SELECT status, rag_indexed, transcript_id, provider, transcript_segment_count
            FROM youtube_video_acquisitions WHERE video_id=%s
        """, (video["video_id"],))
        self.assertEqual(acquisition, [("indexed", True, transcript_id, "youtube_transcript_api", 2)])

        eligible = self.query(
            "SELECT COUNT(*) FROM eligible_rag_articles WHERE id=%s",
            (stored["article_id"],),
        )
        self.assertEqual(eligible[0][0], 1)

        inspection = get_transcript_inspection(video["video_id"], db_config=TEST_DB)
        self.assertEqual(inspection["transcript_id"], transcript_id)
        self.assertEqual(len(inspection["segments"]), 2)
        self.assertTrue(inspection["rag_available"])
        status = get_acquisition_status(video["video_id"], db_config=TEST_DB)
        self.assertEqual(status["status"], "indexed")

    def test_reprocessing_same_video_reuses_one_active_transcript(self):
        suffix = uuid.uuid4().hex[:10]
        video = video_row(suffix)
        payload = transcript_payload(video, f"PUBTEST{suffix.upper()}")
        first = self.persist(video, payload)
        second = self.persist(video, payload)

        self.assertEqual(first["transcript_id"], second["transcript_id"])
        rows = self.query("""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE dt.is_active)
            FROM document_transcripts dt
            JOIN source_documents sd ON sd.id = dt.source_document_id
            WHERE sd.source_item_id=%s
        """, (video["video_id"],))
        self.assertEqual(rows[0], (1, 1))
        segments = self.query(
            "SELECT COUNT(*) FROM document_transcript_segments WHERE transcript_id=%s",
            (first["transcript_id"],),
        )
        self.assertEqual(segments[0][0], 2)
        chunks = self.query(
            "SELECT COUNT(*) FROM article_chunks WHERE article_id=%s AND is_active",
            (first["article_id"],),
        )
        self.assertEqual(chunks[0][0], 2)

    def test_new_transcript_version_keeps_one_active_and_deactivates_old_chunks(self):
        suffix = uuid.uuid4().hex[:10]
        video = video_row(suffix)
        first = self.persist(video, transcript_payload(video, f"PUBTESTOLD{suffix.upper()}", segment_count=2))
        second = self.persist(video, transcript_payload(video, f"PUBTESTNEW{suffix.upper()}", segment_count=3))

        self.assertNotEqual(first["transcript_id"], second["transcript_id"])
        rows = self.query("""
            SELECT COUNT(*), COUNT(*) FILTER (WHERE dt.is_active),
                   MAX(dt.id) FILTER (WHERE dt.is_active)
            FROM document_transcripts dt
            JOIN source_documents sd ON sd.id = dt.source_document_id
            WHERE sd.source_item_id=%s
        """, (video["video_id"],))
        self.assertEqual(rows[0], (2, 1, second["transcript_id"]))

        active_chunks = self.query("""
            SELECT COUNT(*), MIN(transcript_id), MAX(transcript_id)
            FROM article_chunks WHERE article_id=%s AND is_active
        """, (second["article_id"],))
        self.assertEqual(active_chunks[0], (3, second["transcript_id"], second["transcript_id"]))
        old_active = self.query("""
            SELECT COUNT(*) FROM article_chunks
            WHERE article_id=%s AND transcript_id=%s AND is_active
        """, (second["article_id"], first["transcript_id"]))
        self.assertEqual(old_active[0][0], 0)

        eligible = self.query(
            "SELECT COUNT(*) FROM eligible_rag_articles WHERE id=%s",
            (second["article_id"],),
        )
        self.assertEqual(eligible[0][0], 1)

    def test_persistence_failure_rolls_back_all_rows(self):
        suffix = uuid.uuid4().hex[:10]
        video = video_row(suffix)
        payload = transcript_payload(video, f"PUBTESTFAIL{suffix.upper()}")
        with patch(
            "src.public_transcript_pipeline._upsert_article_anchor",
            side_effect=RuntimeError("synthetic anchor failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic anchor failure"):
                self.persist(video, payload)
        rows = self.query(
            "SELECT COUNT(*) FROM source_documents WHERE source_type='youtube' AND source_item_id=%s",
            (video["video_id"],),
        )
        self.assertEqual(rows[0][0], 0)
        rows = self.query(
            "SELECT COUNT(*) FROM analyzed_articles WHERE canonical_url=%s",
            (video["original_url"],),
        )
        self.assertEqual(rows[0][0], 0)

    def test_failure_status_is_stored_without_a_transcript(self):
        suffix = uuid.uuid4().hex[:10]
        video = video_row(suffix)
        record_acquisition_failure(
            video,
            status="transcription_required",
            status_reason="cohere_service_unavailable",
            next_action="retry_audio_transcription",
            error="Cohere transcription service returned HTTP 503",
            audio_retained=True,
            audio_path=f"data/youtube_audio/{video['video_id']}",
            db_config=TEST_DB,
        )
        status = get_acquisition_status(video["video_id"], db_config=TEST_DB)
        self.assertEqual(status["status"], "transcription_required")
        self.assertTrue(status["audio_retained"])
        self.assertIn("503", status["last_error"])
        inspection = get_transcript_inspection(video["video_id"], db_config=TEST_DB)
        self.assertIsNone(inspection["transcript_id"])
        self.assertEqual(inspection["segments"], [])
        self.assertFalse(inspection["rag_available"])

    def test_retrieval_returns_video_timestamp_and_keeps_newspaper_article(self):
        suffix = uuid.uuid4().hex[:10]
        marker = f"PUBTEST{suffix.upper()}"
        video = video_row(suffix)
        video["title"] = f"فيديو اختبار {marker}"
        stored = self.persist(video, transcript_payload(video, marker))

        newspaper_url = f"https://paper.example.invalid/pubtest-{suffix}"
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute("""
                INSERT INTO analyzed_articles
                    (canonical_url, source_name, title, published_at, category, tone, summary_generated)
                VALUES (%s, 'Synthetic Newspaper', %s, NOW(), 'News', 'neutral', %s)
                RETURNING id
            """, (newspaper_url, f"Newspaper {marker}", f"Newspaper report {marker}"))
            newspaper_id = cur.fetchone()[0]
            cur.execute("""
                INSERT INTO article_chunks
                    (article_id, chunk_index, chunk_type, chunk_text, category, source_name,
                     published_at, embedding, is_active)
                VALUES (%s, 0, 'article_summary', %s, 'News', 'Synthetic Newspaper',
                        NOW(), %s, TRUE)
            """, (newspaper_id, f"Newspaper evidence {marker}", [0.01] * 8))

        from src.rag_engine import _GLOBAL_RAG_CACHE, _execute_answer_question_with_rag, hybrid_retrieve

        with patch("src.rag_engine.get_db_config", return_value=TEST_DB):
            retrieved = hybrid_retrieve(marker, top_k=5, source_types=("newspaper", "youtube"))
        urls = {row["canonical_url"] for row in retrieved}
        self.assertIn(video["original_url"], urls)
        self.assertIn(newspaper_url, urls)

        video_hit = next(row for row in retrieved if row["canonical_url"] == video["original_url"])
        self.assertEqual(video_hit["source_type"], "youtube")
        self.assertEqual(video_hit["source_id"], video["video_id"])
        self.assertEqual(video_hit["transcript_provenance"], "youtube_manual_caption")
        self.assertEqual(video_hit["evidence_start_ms"], 1000)
        self.assertEqual(video_hit["evidence_end_ms"], 5000)

        class MockResponse(BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()

        prompts = []

        def mock_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode("utf-8"))
            prompts.append(payload["messages"][1]["content"])
            answer = {"choices": [{"message": {"content": "وردت التفاصيل في التقرير [1] والفيديو [2]."}}]}
            return MockResponse(json.dumps(answer, ensure_ascii=False).encode("utf-8"))

        from src.query_router import RoutedQuery

        _GLOBAL_RAG_CACHE.clear()
        with patch("src.query_router.route_query", return_value=RoutedQuery(intent="news_search", original_query=marker)), \
             patch("src.rag_engine.get_db_config", return_value=TEST_DB), \
             patch("src.rag_engine.get_rag_llm_config", return_value={
                 "model": "mock", "base_url": "https://mock.invalid", "api_key": "test", "timeout": "1",
             }), \
             patch("src.rag_engine.urllib.request.urlopen", side_effect=mock_urlopen):
            result = _execute_answer_question_with_rag(marker, top_k=5, source_types=("newspaper", "youtube"))

        sources = {source["canonical_url"]: source for source in result["sources"]}
        self.assertIn(video["original_url"], sources)
        self.assertIn(newspaper_url, sources)
        source = sources[video["original_url"]]
        self.assertEqual(source["source_type"], "youtube")
        self.assertEqual(source["source_id"], video["video_id"])
        self.assertEqual(source["transcript_provenance"], "youtube_manual_caption")
        self.assertEqual(source["evidence_start_ms"], 1000)
        self.assertEqual(source["timestamp_url"], f"{video['original_url']}&t=1")
        self.assertIn(marker, source["supporting_quote"])
        self.assertIn(marker, prompts[0])
        _GLOBAL_RAG_CACHE.clear()

    def test_category_and_governorate_filters_do_not_hide_public_video_evidence(self):
        suffix = uuid.uuid4().hex[:10]
        marker = f"PUBTESTFILTER{suffix.upper()}"
        video = video_row(suffix)
        video["title"] = f"فيديو اختبار {marker}"
        self.persist(video, transcript_payload(video, marker))

        from src.rag_engine import hybrid_retrieve

        with patch("src.rag_engine.get_db_config", return_value=TEST_DB):
            rows = hybrid_retrieve(
                marker,
                top_k=5,
                source_types=("youtube",),
                category="حوادث",
                governorate="الجيزة",
            )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["source_id"], video["video_id"])
        self.assertEqual(rows[0]["source_type"], "youtube")
        self.assertEqual(rows[0]["evidence_start_ms"], 1000)

    def test_retrieval_by_source_document_id_returns_active_timestamped_chunks(self):
        suffix = uuid.uuid4().hex[:10]
        video = video_row(suffix)
        stored = self.persist(video, transcript_payload(video, f"PUBTEST{suffix.upper()}"))
        rows = self.query("""
            SELECT COUNT(*), MIN(ac.evidence_start_ms), MAX(ac.evidence_end_ms),
                   COUNT(*) FILTER (WHERE ac.embedding IS NOT NULL)
            FROM source_documents sd
            JOIN document_transcripts dt ON dt.source_document_id = sd.id AND dt.is_active
            JOIN article_chunks ac ON ac.transcript_id = dt.id AND ac.is_active
            WHERE sd.id = %s
        """, (stored["source_document_id"],))
        self.assertEqual(rows[0], (2, 1000, 9000, 2))


if __name__ == "__main__":
    unittest.main()
