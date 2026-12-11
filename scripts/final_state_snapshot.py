"""Capture a read-only snapshot of the final database and API state.

Run this after the backend is healthy.  It reads counts from PostgreSQL and
the public overview endpoints; it never writes to the database or triggers
discovery.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import psycopg2
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db_loader import get_db_config

BASE = "http://127.0.0.1:8000"


def get(path: str):
    response = requests.get(BASE + path, timeout=60)
    content_type = response.headers.get("content-type", "")
    body = (
        response.json()
        if content_type.startswith("application/json")
        else response.text
    )
    return response.status_code, body


def main() -> None:
    conn = psycopg2.connect(**get_db_config(), connect_timeout=10)
    try:
        with conn.cursor() as cur:
            def one(sql: str, params: tuple = ()):
                cur.execute(sql, params)
                row = cur.fetchone()
                return row[0] if row else None

            print("DB_STATE")
            for label, sql in [
                ("analyzed_articles", "SELECT COUNT(*) FROM analyzed_articles"),
                (
                    "eligible_rag_articles",
                    "SELECT COUNT(*) FROM eligible_rag_articles",
                ),
                (
                    "youtube_candidates",
                    "SELECT COUNT(*) FROM youtube_discovery_candidates",
                ),
                (
                    "youtube_acquisitions",
                    "SELECT COUNT(*) FROM youtube_video_acquisitions",
                ),
                (
                    "youtube_transcripts_active",
                    "SELECT COUNT(*) FROM document_transcripts WHERE is_active",
                ),
                (
                    "youtube_chunks_active",
                    "SELECT COUNT(*) FROM article_chunks "
                    "WHERE is_active AND transcript_id IS NOT NULL",
                ),
                (
                    "youtube_chunks_embedded",
                    "SELECT COUNT(*) FROM article_chunks "
                    "WHERE is_active AND transcript_id IS NOT NULL "
                    "AND embedding IS NOT NULL",
                ),
                (
                    "youtube_discovery_checkpoints",
                    "SELECT COUNT(*) FROM youtube_discovery_checkpoints",
                ),
                (
                    "approvals_total",
                    "SELECT COUNT(*) FROM rag_discovery_approvals",
                ),
                (
                    "discovery_runs",
                    "SELECT COUNT(*) FROM youtube_discovery_runs",
                ),
            ]:
                print(label, one(sql))

            cur.execute(
                "SELECT status, COUNT(*) FROM youtube_video_acquisitions "
                "GROUP BY status ORDER BY status"
            )
            print("acquisition_statuses", cur.fetchall())

            cur.execute(
                "SELECT status, COUNT(*) FROM rag_discovery_approvals "
                "GROUP BY status ORDER BY status"
            )
            print("approval_statuses", cur.fetchall())

            cur.execute(
                "SELECT acquisition_method, COUNT(*) FROM "
                "youtube_video_acquisitions WHERE status='indexed' "
                "GROUP BY acquisition_method ORDER BY acquisition_method"
            )
            print("indexed_methods", cur.fetchall())

            cur.execute(
                "SELECT acquisition_method, COUNT(*) FROM document_transcripts "
                "WHERE is_active GROUP BY acquisition_method "
                "ORDER BY acquisition_method"
            )
            print("transcript_methods", cur.fetchall())

            cur.execute(
                "SELECT status, COUNT(*) FROM youtube_discovery_runs "
                "GROUP BY status ORDER BY status"
            )
            print("run_statuses", cur.fetchall())

            cur.execute(
                "SELECT id, status, error, completed_at "
                "FROM rag_discovery_approvals ORDER BY id DESC LIMIT 3"
            )
            print("latest_approvals", cur.fetchall())
    finally:
        conn.close()

    print("API_STATE")
    for path in ("/api/overview", "/api/youtube/overview", "/api/governorates"):
        status, body = get(path)
        print(path, status)
        if isinstance(body, dict):
            if path == "/api/overview":
                print("  counts", body.get("counts"))
                print(
                    "  categories",
                    len(body.get("categories") or []),
                    "sources",
                    len(body.get("sources") or []),
                )
            elif path == "/api/youtube/overview":
                print("  funnel", body.get("funnel"))
                print("  transcripts", body.get("transcripts"))
            else:
                print("  keys", sorted(body.keys()))
                governorates = body.get("governorates") or []
                print("  governorates", len(governorates))
                if governorates:
                    print(
                        "  sample",
                        json.dumps(governorates[0], ensure_ascii=False)[:400],
                    )


if __name__ == "__main__":
    main()
