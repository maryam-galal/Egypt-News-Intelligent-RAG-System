"""Integration checks for additive Gold loading against a disposable DB only."""

from __future__ import annotations

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import psycopg2

from src.db_loader import DEFAULT_SCHEMA_SQL, load_gold_articles_to_postgres
from src.rag_engine import sync_rag_chunks_and_embeddings


# Deliberately fixed and unmistakably disposable. Never read project .env here.
TEST_DB_CONFIG = {
    "host": "127.0.0.1",
    "port": 55440,
    "dbname": "egypt_news_gold_loader_test",
    "user": "postgres",
    "password": "",
}


def _article(url: str, **changes):
    row = {
        "canonical_url": url,
        "source_name": "Test Newspaper",
        "title": "Baseline headline",
        "published_at": "2026-01-02T10:00:00+02:00",
        "category": "Local",
        "tone": "neutral",
        "summary_generated": "Existing approved summary with meaningful details.",
        "analysis_status": "completed",
        "entities": [{"name": "Test Agency", "type": "organization"}],
        "country_impacts": [{"country_code": "EG", "label": "positive", "rationale": "Existing rationale", "evidence": "Existing evidence", "confidence": "high", "confidence_score": 80}],
        "event": {
            "event_title": "Existing event",
            "event_description": "Existing event description",
            "event_type": "announcement",
            "action": "announced",
            "event_status": "reported",
            "event_date": "2026-01-02",
            "expected_outcome": "Existing outcome",
            "main_entities": ["Test Agency"],
            "locations": [{"governorate": "Cairo", "city": "Cairo"}],
        },
        "issues": [{"sector": "services", "issue_type": "service_update", "issue_description": "Existing issue", "governorate_name": "Cairo", "severity": "low", "evidence": "Existing issue evidence"}],
    }
    row.update(changes)
    return row


class SafeGoldLoaderIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if TEST_DB_CONFIG["dbname"] != "egypt_news_gold_loader_test":
            raise RuntimeError("Refusing to run outside the named disposable Gold loader database")
        try:
            cls.conn = psycopg2.connect(**TEST_DB_CONFIG)
        except psycopg2.OperationalError as exc:
            raise unittest.SkipTest(
                "disposable Gold loader database is not running on "
                f"{TEST_DB_CONFIG['host']}:{TEST_DB_CONFIG['port']}: {exc}"
            ) from None
        with cls.conn.cursor() as cur:
            cur.execute("SELECT current_database();")
            actual = cur.fetchone()[0]
        cls.conn.commit()
        if actual != "egypt_news_gold_loader_test":
            cls.conn.close()
            raise RuntimeError(f"Refusing database {actual!r}; expected disposable test database")
        cls.conn.autocommit = True
        with cls.conn.cursor() as cur:
            cur.execute(DEFAULT_SCHEMA_SQL.read_text(encoding="utf-8"))
            cur.execute((Path(__file__).resolve().parents[1] / "sql/migrations/001_source_documents.sql").read_text(encoding="utf-8"))
            cur.execute((Path(__file__).resolve().parents[1] / "sql/migrations/002_llm_failure_identity.sql").read_text(encoding="utf-8"))
            cur.execute((Path(__file__).resolve().parents[1] / "sql/migrations/003_youtube_channel_registry.sql").read_text(encoding="utf-8"))
            cur.execute((Path(__file__).resolve().parents[1] / "sql/migrations/003_youtube_channel_registry.sql").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def _load(self, rows, *, rag_sync=None, extras=None):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "gold.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            extras = extras or {}
            sidecars = {}
            for name, filename in (
                ("alerts", "alerts.json"),
                ("clusters", "clusters.json"),
                ("digest", "digest.json"),
                ("failures", "failures.json"),
            ):
                sidecar = Path(tmp) / filename
                value = extras.get(name)
                if value is not None:
                    sidecar.write_text(json.dumps(value), encoding="utf-8")
                else:
                    value = [] if name != "digest" else {}
                    sidecar.write_text(json.dumps(value), encoding="utf-8")
                sidecars[name] = sidecar
            with patch("src.rag_engine.sync_rag_chunks_and_embeddings", rag_sync or return_empty_rag):
                return load_gold_articles_to_postgres(
                    path,
                    db_config=TEST_DB_CONFIG,
                    alerts_json_path=sidecars["alerts"],
                    clusters_json_path=sidecars["clusters"],
                    digest_json_path=sidecars["digest"],
                    failures_json_path=sidecars["failures"],
                )

    def _scalar(self, sql, params=()):
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchone()[0]

    def test_merge_is_idempotent_preserves_existing_and_relations(self):
        first_url = "https://loader-test.invalid/retained-article"
        unrelated_url = "https://loader-test.invalid/unrelated-existing"
        new_url = "https://loader-test.invalid/new-article"
        cluster_old = {"cluster_id": "keep-cluster", "main_title": "Kept cluster", "category": "Local", "summary": "Kept summary", "egypt_impact_label": "positive", "confidence_score": 75, "sources": [{"canonical_url": first_url, "source_name": "Test Newspaper", "title": "Baseline headline"}]}
        alert = {"canonical_url": first_url, "title": "Existing alert", "impact_label": "positive", "rationale": "Existing rationale", "evidence": "Existing evidence", "confidence_score": 70}
        digest = {"generated_at_cairo": "2026-01-03T08:00:00+02:00", "window_hours": 24, "articles_evaluated": 2, "items": ["existing"]}
        failure = {"canonical_url": first_url, "error_type": "Timeout", "error_message": "transient"}
        base_extras = {"clusters": [cluster_old], "alerts": [alert], "digest": digest, "failures": [failure]}
        self._load([_article(first_url), _article(unrelated_url, title="Unrelated article")], extras=base_extras)

        update = _article(
            first_url,
            title="Updated headline",
            summary_generated="",  # empty analysis must not erase approved summary
            entities=[],
            country_impacts=[],
            event={"event_title": "Updated event", "locations": [{"governorate": "Cairo", "city": "Cairo"}]},
            issues=[],
        )
        new = _article(new_url, title="New article", event=None, issues=[])
        cluster_new = {"cluster_id": "new-cluster", "main_title": "New cluster", "category": "Local", "summary": "New summary", "egypt_impact_label": "neutral", "confidence_score": 50, "sources": [{"canonical_url": new_url, "source_name": "Test Newspaper", "title": "New article"}]}
        update_extras = {"clusters": [cluster_new], "alerts": [alert], "digest": digest, "failures": [failure]}
        self._load([update, new], extras=update_extras)
        self._load([update, new], extras=update_extras)
        self._load([{"canonical_url": first_url, "title": "Sparse update"}], extras={})

        self.assertEqual(self._scalar("SELECT COUNT(*) FROM analyzed_articles WHERE canonical_url = %s", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM analyzed_articles WHERE canonical_url = %s", (new_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM analyzed_articles WHERE canonical_url = %s", (unrelated_url,)), 1)
        self.assertEqual(self._scalar("SELECT title FROM analyzed_articles WHERE canonical_url = %s", (first_url,)), "Sparse update")
        self.assertEqual(self._scalar("SELECT category FROM analyzed_articles WHERE canonical_url = %s", (first_url,)), "Local")
        self.assertEqual(self._scalar("SELECT summary_generated FROM analyzed_articles WHERE canonical_url = %s", (first_url,)), "Existing approved summary with meaningful details.")
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM article_entities e JOIN analyzed_articles a ON a.id=e.article_id WHERE a.canonical_url=%s", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM country_impact_assessments i JOIN analyzed_articles a ON a.id=i.article_id WHERE a.canonical_url=%s", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT event_title FROM article_events e JOIN analyzed_articles a ON a.id=e.article_id WHERE a.canonical_url=%s", (first_url,)), "Updated event")
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM event_locations l JOIN article_events e ON e.id=l.event_id JOIN analyzed_articles a ON a.id=e.article_id WHERE a.canonical_url=%s", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM article_issues i JOIN analyzed_articles a ON a.id=i.article_id WHERE a.canonical_url=%s", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM source_documents WHERE source_item_id=%s", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM story_clusters WHERE cluster_id='keep-cluster'"), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM story_clusters WHERE cluster_id='new-cluster'"), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM story_cluster_articles WHERE cluster_id='keep-cluster' AND canonical_url=%s", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM high_impact_alerts WHERE canonical_url=%s", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM daily_digests WHERE generated_at_cairo='2026-01-03T08:00:00+02:00'"), 1)
        self.assertGreaterEqual(self._scalar("SELECT COUNT(*) FROM llm_failures WHERE canonical_url=%s AND error_type='Timeout'", (first_url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM llm_failures WHERE canonical_url=%s AND error_type='Timeout' AND failure_key IS NOT NULL", (first_url,)), 1)

    def test_rag_chunks_are_retained_and_reused(self):
        url = "https://loader-test.invalid/rag-article"
        self._load([_article(url)])
        fake_vectors = lambda texts, **kwargs: [[0.1, 0.2, 0.3] for _ in texts]
        with patch("src.rag_engine.embed_texts_ollama", side_effect=fake_vectors):
            sync_rag_chunks_and_embeddings(batch_limit=20, db_config=TEST_DB_CONFIG)
            before = self._scalar("SELECT COUNT(*) FROM article_chunks")
            sync_rag_chunks_and_embeddings(batch_limit=20, db_config=TEST_DB_CONFIG)
        self.assertGreater(before, 0)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM article_chunks"), before)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM article_chunks WHERE embedding IS NULL"), 0)

    def test_concurrent_loads_do_not_duplicate_issue_or_location_facts(self):
        url = "https://loader-test.invalid/concurrent-article"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            gold = root / "gold.json"
            gold.write_text(json.dumps([_article(url)]), encoding="utf-8")
            sidecars = {}
            for name in ("alerts", "clusters", "digest", "failures"):
                sidecar = root / f"{name}.json"
                sidecar.write_text(json.dumps({} if name == "digest" else []), encoding="utf-8")
                sidecars[name] = sidecar

            def load_once():
                return load_gold_articles_to_postgres(
                    gold,
                    db_config=TEST_DB_CONFIG,
                    alerts_json_path=sidecars["alerts"],
                    clusters_json_path=sidecars["clusters"],
                    digest_json_path=sidecars["digest"],
                    failures_json_path=sidecars["failures"],
                )

            with patch("src.rag_engine.sync_rag_chunks_and_embeddings", return_empty_rag):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(lambda _: load_once(), range(2)))

        self.assertEqual(self._scalar("SELECT COUNT(*) FROM analyzed_articles WHERE canonical_url=%s", (url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM article_events e JOIN analyzed_articles a ON a.id=e.article_id WHERE a.canonical_url=%s", (url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM event_locations l JOIN article_events e ON e.id=l.event_id JOIN analyzed_articles a ON a.id=e.article_id WHERE a.canonical_url=%s", (url,)), 1)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM article_issues i JOIN analyzed_articles a ON a.id=i.article_id WHERE a.canonical_url=%s", (url,)), 1)

    def test_failed_load_rolls_back_article_and_children(self):
        url = "https://loader-test.invalid/rollback-article"
        bad = _article(url, event={"event_title": "Will fail", "event_date": "not-a-date"})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps([bad]), encoding="utf-8")
            with self.assertRaises(psycopg2.Error):
                load_gold_articles_to_postgres(path, db_config=TEST_DB_CONFIG)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM analyzed_articles WHERE canonical_url=%s", (url,)), 0)
        self.assertEqual(self._scalar("SELECT COUNT(*) FROM source_documents WHERE source_item_id=%s", (url,)), 0)

    def test_youtube_registry_is_research_only_and_defaults_closed(self):
        key = f"test-candidate-{uuid4()}"
        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO youtube_channel_registry (candidate_key, channel_name)
                VALUES (%s, %s)
                RETURNING id, verification_status, ownership_evidence_status, api_ingestion_enabled;
                """,
                (key, "Disposable test channel"),
            )
            registry_id, verification, owner_status, ingestion_enabled = cur.fetchone()
            cur.execute(
                """
                INSERT INTO youtube_channel_registry_evidence (
                    registry_channel_id, evidence_role, source_class, source_url, evidence_note
                ) VALUES (%s, 'identity', 'search_index', %s, %s);
                """,
                (registry_id, "https://research-fixture.invalid/channel", "Test evidence only"),
            )
            cur.execute(
                "SELECT COUNT(*) FROM youtube_channel_registry_evidence WHERE registry_channel_id=%s;",
                (registry_id,),
            )
            evidence_count = cur.fetchone()[0]
        self.conn.commit()
        self.assertEqual((verification, owner_status, ingestion_enabled), ("candidate", "unknown", False))
        self.assertEqual(evidence_count, 1)


def return_empty_rag(**kwargs):
    return {"chunks_embedded": 0}


if __name__ == "__main__":
    unittest.main()
