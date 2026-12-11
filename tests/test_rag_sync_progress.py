"""Focused unit coverage for RAG chunk-generation progress and retry behavior."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from src import rag_engine


NOW = datetime(2026, 11, 29, tzinfo=timezone.utc)


def _article(article_id: int, published_at: datetime, summary: str = "A verified article summary.") -> dict:
    return {
        "article_id": article_id,
        "title": f"Article {article_id}",
        "summary_generated": summary,
        "category": "news",
        "source_name": "test source",
        "published_at": published_at,
        "source_document_id": None,
        "source_type": None,
        "impact_label": None,
        "impact_level": None,
        "impact_scope": None,
        "rationale": None,
        "evidence": None,
        "event_title": None,
        "event_description": None,
        "event_type": None,
        "event_status": None,
        "expected_outcome": None,
        "entities_list": None,
        "primary_governorate": None,
        "issues_summary": None,
        "updated_at": NOW - timedelta(days=1),
    }


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.rows = []
        self.row = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, query, params=None):
        sql = " ".join(query.lower().split())
        params = params or ()
        self.rows = []
        self.row = None

        if "with pending_article_ids as" in sql:
            pending = [a for a in self.conn.articles.values() if not self.conn.has_current_summary(a)]
            pending.sort(key=lambda a: (a["published_at"], a["article_id"]), reverse=True)
            limit = int(params[0])
            selected = pending[:limit]
            self.conn.selected_batches.append([a["article_id"] for a in selected])
            self.rows = [dict(a) for a in selected]
            if self.conn.duplicate_selected_rows and self.rows:
                self.rows.append(dict(self.rows[0]))
        elif "select count(*) as pending" in sql and "from eligible_gold_articles aa" in sql:
            self.row = {"pending": sum(not self.conn.has_current_summary(a) for a in self.conn.articles.values())}
        elif "select id, chunk_text from article_chunks" in sql:
            candidates = [c for c in self.conn.chunks.values() if c["is_active"] and c["embedding"] is None]
            candidates.sort(key=lambda c: c["published_at"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
            self.rows = [{"id": c["id"], "chunk_text": c["chunk_text"]} for c in candidates[: int(params[0])]]
        elif sql.startswith("insert into article_chunks"):
            article_id, chunk_index, chunk_type, chunk_text, governorate, category, source_name, published_at, transcript_id, start_ms, end_ms, discourse_role = params
            key = (article_id, chunk_index)
            existing = self.conn.chunks.get(key)
            inserted = existing is None
            embedding = None if inserted or existing["chunk_text"] != chunk_text else existing["embedding"]
            self.conn.chunks[key] = {
                "id": self.conn.next_chunk_id if inserted else existing["id"],
                "article_id": article_id,
                "chunk_index": chunk_index,
                "chunk_type": chunk_type,
                "chunk_text": chunk_text,
                "embedding": embedding,
                "is_active": True,
                "published_at": published_at,
                "updated_at": NOW,
            }
            if inserted:
                self.conn.next_chunk_id += 1
            self.row = {"inserted": inserted}
        elif sql.startswith("update article_chunks set embedding"):
            vector, chunk_id = params
            for chunk in self.conn.chunks.values():
                if chunk["id"] == chunk_id:
                    chunk["embedding"] = list(vector)
                    break
        elif "select count(*) as total, count(embedding) as embedded" in sql:
            self.row = {
                "total": len(self.conn.chunks),
                "embedded": sum(c["embedding"] is not None for c in self.conn.chunks.values()),
            }
        elif "from article_chunks ac" in sql and "select count(*) as pending" in sql:
            self.row = {
                "pending": sum(c["is_active"] and c["embedding"] is None for c in self.conn.chunks.values())
            }

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.row


class _FakeConnection:
    def __init__(self, articles, chunks=None, duplicate_selected_rows=False):
        self.articles = {a["article_id"]: dict(a) for a in articles}
        self.chunks = {}
        self.next_chunk_id = 1
        self.selected_batches = []
        self.duplicate_selected_rows = duplicate_selected_rows
        if chunks:
            for chunk in chunks:
                item = dict(chunk)
                self.chunks[(item["article_id"], item["chunk_index"])] = item
                self.next_chunk_id = max(self.next_chunk_id, item["id"] + 1)

    def has_current_summary(self, article):
        return any(
            c["article_id"] == article["article_id"]
            and c["chunk_type"] == "article_summary"
            and c["is_active"]
            and c["updated_at"] >= article["updated_at"]
            for c in self.chunks.values()
        )

    def cursor(self):
        return _FakeCursor(self)

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


class RagSyncProgressTests(unittest.TestCase):
    def run_sync(self, conn, *, batch_limit=10, builder=None, embedder=None):
        builder_patch = patch("src.rag_engine._build_chunks_for_article_row", side_effect=builder) if builder else patch(
            "src.rag_engine._build_chunks_for_article_row", wraps=rag_engine._build_chunks_for_article_row
        )
        embedder_patch = patch("src.rag_engine.embed_texts_ollama", side_effect=embedder) if embedder else patch(
            "src.rag_engine.embed_texts_ollama", side_effect=lambda texts, **_kwargs: [[1.0, 0.0] for _ in texts]
        )
        with patch("src.rag_engine.psycopg2.connect", return_value=conn), patch(
            "src.rag_engine.ensure_schema", return_value=None
        ), builder_patch, embedder_patch:
            return rag_engine.sync_rag_chunks_and_embeddings(batch_limit=batch_limit, db_config={"dbname": "unit"})

    def test_current_null_embedding_does_not_block_missing_article(self):
        current = _article(1, NOW - timedelta(hours=1))
        missing = _article(2, NOW - timedelta(days=2))
        conn = _FakeConnection(
            [current, missing],
            chunks=[{
                "id": 10, "article_id": 1, "chunk_index": 0, "chunk_type": "article_summary",
                "chunk_text": "existing", "embedding": None, "is_active": True,
                "published_at": current["published_at"], "updated_at": NOW,
            }],
        )
        stats = self.run_sync(conn, batch_limit=1)
        self.assertEqual(conn.selected_batches[0], [2])
        self.assertEqual(stats["articles_selected"], 1)
        self.assertEqual(stats["remaining_pending_articles"], 0)
        self.assertEqual(stats["chunks_inserted"], 1)

    def test_stale_summary_refresh_preserves_unchanged_embedding(self):
        article = _article(4, NOW - timedelta(days=3))
        existing = {
            "id": 11, "article_id": 4, "chunk_index": 0, "chunk_type": "article_summary",
            "chunk_text": None, "embedding": [0.25, 0.75], "is_active": True,
            "published_at": article["published_at"], "updated_at": NOW - timedelta(days=2),
        }
        built = rag_engine._build_chunks_for_article_row(article)
        existing["chunk_text"] = built[0]["chunk_text"]
        conn = _FakeConnection([article], [existing])
        stats = self.run_sync(conn)
        refreshed = conn.chunks[(4, 0)]
        self.assertEqual(refreshed["embedding"], [0.25, 0.75])
        self.assertEqual(refreshed["updated_at"], NOW)
        self.assertEqual(stats["chunks_updated"], 1)
        self.assertEqual(stats["chunks_awaiting_embeddings"], 0)

    def test_embedding_only_update_does_not_make_a_chunk_look_newer(self):
        article = _article(41, NOW - timedelta(days=2))
        old_chunk_time = NOW - timedelta(hours=1)
        current = {
            "id": 111, "article_id": 41, "chunk_index": 0, "chunk_type": "article_summary",
            "chunk_text": rag_engine._build_chunks_for_article_row(article)[0]["chunk_text"],
            "embedding": None, "is_active": True, "published_at": article["published_at"],
            "updated_at": old_chunk_time,
        }
        conn = _FakeConnection([article], [current])
        self.run_sync(conn)
        self.assertEqual(conn.chunks[(41, 0)]["updated_at"], old_chunk_time)

    def test_changed_text_invalidates_embedding_and_reports_embed_failure(self):
        article = _article(5, NOW - timedelta(days=2))
        existing = {
            "id": 12, "article_id": 5, "chunk_index": 0, "chunk_type": "article_summary",
            "chunk_text": "old text", "embedding": [0.5, 0.5], "is_active": True,
            "published_at": article["published_at"], "updated_at": NOW - timedelta(days=2),
        }
        conn = _FakeConnection([article], [existing])
        def failed_embed(_texts, **_kwargs):
            raise RuntimeError("test embedding failure")
        stats = self.run_sync(conn, embedder=failed_embed)
        self.assertIsNone(conn.chunks[(5, 0)]["embedding"])
        self.assertEqual(stats["chunks_updated"], 1)
        self.assertEqual(stats["embedding_failures"], 1)
        self.assertEqual(stats["chunks_awaiting_embeddings"], 1)

    def test_event_chunk_does_not_substitute_for_summary_and_duplicate_rows_deduplicate(self):
        article = _article(6, NOW - timedelta(days=1))
        event = {
            "id": 13, "article_id": 6, "chunk_index": 1, "chunk_type": "event_and_issues",
            "chunk_text": "event details", "embedding": [1.0, 0.0], "is_active": True,
            "published_at": article["published_at"], "updated_at": NOW,
        }
        conn = _FakeConnection([article], [event], duplicate_selected_rows=True)
        stats = self.run_sync(conn)
        self.assertEqual(conn.selected_batches[0], [6])
        self.assertEqual(stats["articles_selected"], 1)
        self.assertIn((6, 0), conn.chunks)
        self.assertEqual(conn.chunks[(6, 1)]["chunk_type"], "event_and_issues")

    def test_repeated_calls_advance_to_different_articles(self):
        articles = [_article(i, NOW - timedelta(days=i)) for i in (1, 2, 3)]
        conn = _FakeConnection(articles)
        for _ in range(3):
            self.run_sync(conn, batch_limit=1)
        selected = [batch[0] for batch in conn.selected_batches]
        self.assertEqual(len(set(selected)), 3)
        self.assertEqual(sum(not conn.has_current_summary(a) for a in conn.articles.values()), 0)


if __name__ == "__main__":
    unittest.main()
