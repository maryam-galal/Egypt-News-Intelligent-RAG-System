"""Disposable-PostgreSQL tests. Never reads application configuration or .env."""
import unittest
import json
from copy import deepcopy
from unittest.mock import patch
from uuid import uuid4

import psycopg2

from src.transcript_ingestion import parse_authorized_transcript, persist_authorized_transcript


TEST_DB = {
    "host": "127.0.0.1",
    "port": 55442,
    "dbname": "egypt_transcript_pipeline_utf8_test",
    "user": "postgres",
    "password": "",
}


def _record(suffix):
    from tests.test_transcript_ingestion_unittest import sample
    row = deepcopy(sample())
    vid = f"synthetic-{suffix}"
    row["source"]["video_id"] = vid
    row["source"]["original_url"] = f"https://www.youtube.com/watch?v={vid}"
    row["source"]["title"] = f"Synthetic headline {suffix}"
    row["source"]["channel_id"] = f"channel-{suffix}"
    row["authorization"]["grant_reference"] = f"grant-{suffix}"
    row["transcript"]["segments"][0]["text"] += f" {suffix}"
    row["transcript"]["segments"][1]["text"] += f" {suffix}"
    return row


def _analysis(bundle, summary="Synthetic permitted summary"):
    return {
        "canonical_url": bundle.document.original_url,
        "source_name": bundle.document.source_name,
        "title": bundle.document.title,
        "published_at": bundle.document.published_at,
        "category": "News",
        "tone": "neutral",
        "summary_generated": summary,
        "analysis_status": "completed",
        "entities": [{"name": "Synthetic Entity", "type": "organization"}],
        "country_impacts": [], "event": None, "issues": [],
    }


class TranscriptPersistenceIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            conn = psycopg2.connect(**TEST_DB, connect_timeout=2)
        except psycopg2.OperationalError as exc:
            raise unittest.SkipTest(f"disposable PostgreSQL is not running: {exc}")
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            name = cur.fetchone()[0]
            cur.execute("SELECT to_regclass('public.document_transcripts'), to_regclass('public.eligible_gold_articles')")
            migration_state = cur.fetchone()
        conn.close()
        if name != TEST_DB["dbname"] or not all(migration_state):
            raise RuntimeError("Refusing non-disposable or unmigrated transcript test database")

    def bundle(self):
        from tests.test_transcript_ingestion_unittest import NOW
        suffix = uuid4().hex[:12]
        return suffix, parse_authorized_transcript(_record(suffix), now=NOW)

    def persist(self, bundle, summary="Synthetic permitted summary"):
        # The persistence API intentionally requires a separately reviewed DB
        # grant. Provision that grant only in this explicitly named test DB.
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute("""INSERT INTO content_sources(source_type, source_key, display_name)
                           VALUES ('youtube', %s, %s)
                           ON CONFLICT(source_type, source_key) DO UPDATE
                           SET display_name=EXCLUDED.display_name RETURNING id""",
                        (bundle.document.channel_id, bundle.document.channel_name))
            source_id = cur.fetchone()[0]
            cur.execute("""INSERT INTO source_documents
                           (content_source_id,source_type,source_item_id,original_url,title,published_at,language)
                           VALUES (%s,'youtube',%s,%s,%s,%s,%s)
                           ON CONFLICT(source_type,source_item_id) DO UPDATE
                           SET original_url=EXCLUDED.original_url,title=EXCLUDED.title
                           RETURNING id""",
                        (source_id, bundle.document.source_id, bundle.document.original_url,
                         bundle.document.title, bundle.document.published_at, bundle.document.language))
            source_document_id = cur.fetchone()[0]
            cur.execute("""INSERT INTO document_permissions
                           (source_document_id,authorization_status,grant_reference,granted_by,
                            allowed_operations,reviewed_by,reviewed_at,authorization_basis,
                            license_reference,authorization_evidence_url,retention_policy)
                           VALUES (%s,'authorized',%s,%s,%s::jsonb,'Disposable test reviewer',NOW(),
                                   %s,%s,%s,'indefinite')
                           ON CONFLICT (source_document_id,grant_reference)
                           WHERE grant_reference IS NOT NULL DO NOTHING""",
                        (source_document_id, bundle.grant.grant_reference, bundle.grant.granted_by,
                         json.dumps(sorted(op.value for op in bundle.grant.allowed_operations)),
                         bundle.grant.authorization_basis.value, bundle.grant.license_reference,
                         bundle.grant.authorization_evidence_url))
        return persist_authorized_transcript(
            bundle, _analysis(bundle, summary), db_config=TEST_DB, retention_policy="indefinite"
        )

    def test_repeat_load_is_idempotent_and_preserves_gold_summary(self):
        suffix, bundle = self.bundle()
        self.persist(bundle)
        self.persist(bundle, summary="")
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*), min(summary_generated) FROM analyzed_articles WHERE canonical_url=%s", (bundle.document.original_url,))
            count, summary = cur.fetchone()
            cur.execute("SELECT count(*) FROM document_transcripts dt JOIN source_documents sd ON sd.id=dt.source_document_id WHERE sd.source_item_id=%s", (bundle.document.source_id,))
            transcript_count = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM document_transcript_segments s JOIN document_transcripts dt ON dt.id=s.transcript_id JOIN source_documents sd ON sd.id=dt.source_document_id WHERE sd.source_item_id=%s", (bundle.document.source_id,))
            segment_count = cur.fetchone()[0]
        self.assertEqual((count, summary, transcript_count, segment_count), (1, "Synthetic permitted summary", 1, 2))

    def test_failed_persistence_rolls_back_all_rows(self):
        _, bundle = self.bundle()
        with patch("src.db_loader._replace_issues", side_effect=RuntimeError("synthetic failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                self.persist(bundle)
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM source_documents WHERE source_type='youtube' AND source_item_id=%s", (bundle.document.source_id,))
            self.assertEqual(cur.fetchone()[0], 1)
            cur.execute("SELECT count(*) FROM analyzed_articles WHERE canonical_url=%s", (bundle.document.original_url,))
            self.assertEqual(cur.fetchone()[0], 0)
            cur.execute("SELECT count(*) FROM document_transcripts dt JOIN source_documents sd ON sd.id=dt.source_document_id WHERE sd.source_item_id=%s", (bundle.document.source_id,))
            self.assertEqual(cur.fetchone()[0], 0)

    def test_revoked_grant_is_hidden_from_shared_gold_read_view(self):
        _, bundle = self.bundle()
        self.persist(bundle)
        conn = psycopg2.connect(**TEST_DB)
        try:
            with conn.cursor() as cur:
                cur.execute("UPDATE document_permissions SET revoked_at=NOW(), authorization_status='revoked' WHERE grant_reference=%s", (bundle.grant.grant_reference,))
                cur.execute("SELECT count(*) FROM eligible_gold_articles WHERE canonical_url=%s", (bundle.document.original_url,))
                self.assertEqual(cur.fetchone()[0], 0)
            conn.rollback()
        finally:
            conn.close()

    def test_new_transcript_does_not_remove_existing_newspaper_article(self):
        _, bundle = self.bundle()
        newspaper_url = f"https://example.invalid/article/{uuid4().hex}"
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute("INSERT INTO analyzed_articles (canonical_url,source_name,title,category,summary_generated) VALUES (%s,'Synthetic Paper','Existing paper article','News','Keep this newspaper record')", (newspaper_url,))
        self.persist(bundle)
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM analyzed_articles WHERE canonical_url=%s", (newspaper_url,))
            self.assertEqual(cur.fetchone()[0], 1)

    def test_existing_rag_sync_indexes_timestamped_segments_once(self):
        _, bundle = self.bundle()
        self.persist(bundle)
        from src.rag_engine import hybrid_retrieve, sync_rag_chunks_and_embeddings
        def fake_embeddings(texts, model=None, batch_size=32):
            return [[0.01] * 8 for _ in texts]
        with patch("src.rag_engine.embed_texts_ollama", side_effect=fake_embeddings):
            sync_rag_chunks_and_embeddings(batch_limit=100, db_config=TEST_DB)
            sync_rag_chunks_and_embeddings(batch_limit=100, db_config=TEST_DB)
        with patch("src.rag_engine.get_db_config", return_value=TEST_DB):
            retrieved = hybrid_retrieve(f"synthetic transcript {bundle.document.source_id.split('-')[-1]}", top_k=5, source_types=("youtube",))
        matching = next((row for row in retrieved if row["canonical_url"] == bundle.document.original_url), None)
        self.assertIsNotNone(matching)
        self.assertIn(matching["evidence_start_ms"], (1200, 2300))
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute("""SELECT count(DISTINCT ac.id), min(ac.evidence_start_ms), max(ac.evidence_end_ms)
                FROM article_chunks ac JOIN analyzed_articles aa ON aa.id=ac.article_id
                WHERE aa.canonical_url=%s AND ac.chunk_type='transcript_evidence'""", (bundle.document.original_url,))
            self.assertEqual(cur.fetchone(), (2, 1200, 3100))

    def test_one_retrieval_request_can_return_newspaper_and_video(self):
        suffix, bundle = self.bundle()
        self.persist(bundle)
        paper_url = f"https://example.invalid/article/{suffix}"
        with psycopg2.connect(**TEST_DB) as conn, conn.cursor() as cur:
            cur.execute("""INSERT INTO analyzed_articles
                (canonical_url,source_name,title,category,summary_generated)
                VALUES (%s,'Synthetic Newspaper',%s,'News',%s)""",
                (paper_url, f"Synthetic newspaper {suffix}", f"Synthetic report about {suffix}"))
        from src.rag_engine import hybrid_retrieve, sync_rag_chunks_and_embeddings
        def fake_embeddings(texts, model=None, batch_size=32):
            return [[0.01] * 8 for _ in texts]
        with patch("src.rag_engine.embed_texts_ollama", side_effect=fake_embeddings):
            sync_rag_chunks_and_embeddings(batch_limit=100, db_config=TEST_DB)
        with patch("src.rag_engine.get_db_config", return_value=TEST_DB):
            retrieved = hybrid_retrieve(f"synthetic {suffix}", top_k=10, source_types=("newspaper", "youtube"))
        self.assertEqual({r["source_type"] for r in retrieved}, {"newspaper", "youtube"})
        urls = {r["canonical_url"] for r in retrieved}
        self.assertIn(paper_url, urls)
        self.assertIn(bundle.document.original_url, urls)


if __name__ == "__main__":
    unittest.main()
