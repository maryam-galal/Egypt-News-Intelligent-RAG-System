"""Load LLM-analyzed Gold articles into local PostgreSQL."""

from __future__ import annotations

import json
import argparse
import getpass
import hashlib
import os
from pathlib import Path
from typing import Any

import psycopg2
from psycopg2.extras import Json

from src.storage import resolve_existing_gold_articles_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_DIR = PROJECT_ROOT / "data" / "gold"
DEFAULT_GOLD_JSON = GOLD_DIR / "gold_analyzed_articles.json"
DEFAULT_ALERTS_JSON = GOLD_DIR / "high_impact_alerts.json"
DEFAULT_CLUSTERS_JSON = GOLD_DIR / "story_clusters.json"
DEFAULT_DIGEST_JSON = GOLD_DIR / "daily_digest.json"
DEFAULT_FAILURES_JSON = GOLD_DIR / "llm_failures.json"
DEFAULT_SCHEMA_SQL = PROJECT_ROOT / "sql" / "gold_schema.sql"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"

# Serializes this loader's merge statements so the child-row NOT EXISTS checks
# remain idempotent when two direct loads run concurrently. These are
# transaction-level PostgreSQL advisory-lock keys, not row identifiers.
GOLD_LOAD_LOCK_KEYS = (0x4547, 0x4C44)


def _load_env_file(env_path: Path = DEFAULT_ENV_FILE) -> None:
    """Load local settings for the API/RAG runtime; Gold loads never call this."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def get_db_config() -> dict[str, Any]:
    """Return runtime DB settings for existing API/RAG callers."""
    _load_env_file()
    running_in_docker = Path("/.dockerenv").exists()
    default_host = "host.docker.internal" if running_in_docker else "127.0.0.1"
    host = os.environ.get("GOLD_DB_HOST") or default_host
    if not running_in_docker and host in ("host.docker.internal", "localhost"):
        host = "127.0.0.1"
    return {
        "host": host,
        "port": int(os.environ.get("GOLD_DB_PORT", "5432")),
        "dbname": os.environ.get("GOLD_DB_NAME", "egypt_news_gold"),
        "user": os.environ.get("GOLD_DB_USER", "postgres"),
        "password": os.environ.get("GOLD_DB_PASSWORD", ""),
    }


def ensure_schema(conn: psycopg2.extensions.connection, schema_path: Path = DEFAULT_SCHEMA_SQL) -> None:
    """Apply additive/idempotent Gold DDL inside the caller's transaction."""
    ddl = schema_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(ddl)


def _source_documents_available(cur: psycopg2.extensions.cursor) -> bool:
    """Return whether the additive source identity migration is installed."""
    cur.execute(
        """
        SELECT
            to_regclass('public.content_sources') IS NOT NULL
            AND to_regclass('public.source_documents') IS NOT NULL
            AND EXISTS (
                SELECT 1
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'analyzed_articles'
                  AND column_name = 'source_document_id'
            );
        """
    )
    return bool(cur.fetchone()[0])


def _upsert_source_document(
    cur: psycopg2.extensions.cursor,
    article: dict[str, Any],
    source_type: str = "newspaper",
) -> int:
    """Upsert the shared identity for an article without copying its summary/text."""
    source_name = str(article.get("source_name") or "غير محدد").strip() or "غير محدد"
    source_key = source_name.lower()
    canonical_url = str(article["canonical_url"])

    cur.execute(
        """
        INSERT INTO public.content_sources (source_type, source_key, display_name)
        VALUES (%s, %s, %s)
        ON CONFLICT (source_type, source_key) DO UPDATE SET
            display_name = COALESCE(NULLIF(BTRIM(EXCLUDED.display_name), ''), content_sources.display_name)
        RETURNING id;
        """,
        (source_type, source_key, source_name),
    )
    content_source_id = cur.fetchone()[0]

    analysis_status = str(article.get("analysis_status") or "completed")
    document_status = "analyzed" if analysis_status == "completed" else analysis_status
    cur.execute(
        """
        INSERT INTO public.source_documents (
            content_source_id,
            source_type,
            source_item_id,
            original_url,
            title,
            published_at,
            language,
            processing_status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (source_type, source_item_id) DO UPDATE SET
            content_source_id = CASE WHEN %s THEN EXCLUDED.content_source_id ELSE source_documents.content_source_id END,
            original_url = COALESCE(NULLIF(BTRIM(EXCLUDED.original_url), ''), source_documents.original_url),
            title = COALESCE(NULLIF(BTRIM(EXCLUDED.title), ''), source_documents.title),
            published_at = COALESCE(EXCLUDED.published_at, source_documents.published_at),
            language = COALESCE(NULLIF(BTRIM(EXCLUDED.language), ''), source_documents.language),
            updated_at = NOW()
        RETURNING id;
        """,
        (
            content_source_id,
            source_type,
            canonical_url,
            canonical_url,
            article.get("title") or "",
            article.get("published_at") or None,
            article.get("language") or "ar",
            document_status,
            "source_name" in article,
        ),
    )
    return cur.fetchone()[0]


def _upsert_article(
    cur: psycopg2.extensions.cursor,
    article: dict[str, Any],
    source_document_id: int | None = None,
) -> int:
    """Insert or update an analyzed article and return its primary key id."""
    if source_document_id is not None:
        cur.execute(
            "SELECT source_document_id FROM analyzed_articles WHERE canonical_url = %s FOR UPDATE",
            (article["canonical_url"],),
        )
        existing = cur.fetchone()
        if existing and existing[0] != source_document_id:
            raise ValueError(
                "canonical_url is already owned by a different Gold source document; refusing cross-source update"
            )
        cur.execute(
            """
            INSERT INTO analyzed_articles (
                canonical_url,
                source_name,
                title,
                published_at,
                discussion_date,
                category,
                tone,
                summary_generated,
                analysis_status,
                source_document_id
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (canonical_url) DO UPDATE SET
                source_name = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.source_name), ''), analyzed_articles.source_name) ELSE analyzed_articles.source_name END,
                title = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.title), ''), analyzed_articles.title) ELSE analyzed_articles.title END,
                published_at = COALESCE(EXCLUDED.published_at, analyzed_articles.published_at),
                discussion_date = COALESCE(EXCLUDED.discussion_date, analyzed_articles.discussion_date),
                category = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.category), ''), analyzed_articles.category) ELSE analyzed_articles.category END,
                tone = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.tone), ''), analyzed_articles.tone) ELSE analyzed_articles.tone END,
                summary_generated = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.summary_generated), ''), analyzed_articles.summary_generated) ELSE analyzed_articles.summary_generated END,
                analysis_status = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.analysis_status), ''), analyzed_articles.analysis_status) ELSE analyzed_articles.analysis_status END,
                source_document_id = EXCLUDED.source_document_id,
                updated_at = NOW()
            RETURNING id;
            """,
            (
                article["canonical_url"],
                article.get("source_name") or "غير محدد",
                article.get("title") or "",
                article.get("published_at") or None,
                article.get("discussion_date") or None,
                article.get("category") or "أخبار عامة",
                article.get("tone") or "غير محدد",
                article.get("summary_generated") or "",
                article.get("analysis_status") or "completed",
                source_document_id,
                "source_name" in article,
                "title" in article,
                "category" in article,
                "tone" in article,
                "summary_generated" in article,
                "analysis_status" in article,
            ),
        )
        return cur.fetchone()[0]

    # Keep the original insert path for databases that have not yet received
    # migration 001_source_documents.sql.
    cur.execute(
        """
        INSERT INTO analyzed_articles (
            canonical_url,
            source_name,
            title,
            published_at,
            discussion_date,
            category,
            tone,
            summary_generated,
            analysis_status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (canonical_url) DO UPDATE SET
            source_name = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.source_name), ''), analyzed_articles.source_name) ELSE analyzed_articles.source_name END,
            title = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.title), ''), analyzed_articles.title) ELSE analyzed_articles.title END,
            published_at = COALESCE(EXCLUDED.published_at, analyzed_articles.published_at),
            discussion_date = COALESCE(EXCLUDED.discussion_date, analyzed_articles.discussion_date),
            category = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.category), ''), analyzed_articles.category) ELSE analyzed_articles.category END,
            tone = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.tone), ''), analyzed_articles.tone) ELSE analyzed_articles.tone END,
            summary_generated = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.summary_generated), ''), analyzed_articles.summary_generated) ELSE analyzed_articles.summary_generated END,
            analysis_status = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.analysis_status), ''), analyzed_articles.analysis_status) ELSE analyzed_articles.analysis_status END,
            updated_at = NOW()
        RETURNING id;
        """,
        (
            article["canonical_url"],
            article.get("source_name") or "غير محدد",
            article.get("title") or "",
            article.get("published_at") or None,
            article.get("discussion_date") or None,
            article.get("category") or "أخبار عامة",
            article.get("tone") or "غير محدد",
            article.get("summary_generated") or "",
            article.get("analysis_status") or "completed",
            "source_name" in article,
            "title" in article,
            "category" in article,
            "tone" in article,
            "summary_generated" in article,
            "analysis_status" in article,
        ),
    )
    return cur.fetchone()[0]


def _replace_entities(cur: psycopg2.extensions.cursor, article_id: int, entities: list[dict[str, Any]]) -> int:
    """Add distinct extracted entities; omitted entities are retained."""
    seen: set[tuple[str, str]] = set()
    inserted = 0
    for entity in entities:
        name = str(entity.get("name", "")).strip()
        etype = str(entity.get("type", "")).strip() or "كيان"
        if not name:
            continue
        key = (name, etype)
        if key in seen:
            continue
        seen.add(key)
        cur.execute(
            """
            INSERT INTO article_entities (article_id, entity_name, entity_type)
            VALUES (%s, %s, %s)
            ON CONFLICT (article_id, entity_name, entity_type) DO NOTHING;
            """,
            (article_id, name, etype),
        )
        inserted += cur.rowcount
    return inserted


def _replace_country_impacts(
    cur: psycopg2.extensions.cursor, article_id: int, impacts: list[dict[str, Any]]
) -> int:
    """Merge country impacts, retaining existing values when incoming fields are blank."""
    seen_codes: set[str] = set()
    inserted = 0
    for impact in impacts:
        code = str(impact.get("country_code", "")).strip().upper()
        if not code or code in seen_codes:
            continue
        seen_codes.add(code)
        score = max(0, min(100, int(impact.get("confidence_score", 0))))
        cur.execute(
            """
            INSERT INTO country_impact_assessments (
                article_id,
                country_code,
                impact_label,
                impact_level,
                impact_scope,
                rationale,
                evidence,
                confidence,
                confidence_score,
                score_breakdown
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (article_id, country_code) DO UPDATE SET
                impact_label = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.impact_label), ''), country_impact_assessments.impact_label) ELSE country_impact_assessments.impact_label END,
                impact_level = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.impact_level), ''), country_impact_assessments.impact_level) ELSE country_impact_assessments.impact_level END,
                impact_scope = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.impact_scope), ''), country_impact_assessments.impact_scope) ELSE country_impact_assessments.impact_scope END,
                rationale = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.rationale), ''), country_impact_assessments.rationale) ELSE country_impact_assessments.rationale END,
                evidence = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.evidence), ''), country_impact_assessments.evidence) ELSE country_impact_assessments.evidence END,
                confidence = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.confidence), ''), country_impact_assessments.confidence) ELSE country_impact_assessments.confidence END,
                confidence_score = CASE WHEN %s THEN EXCLUDED.confidence_score ELSE country_impact_assessments.confidence_score END,
                score_breakdown = CASE WHEN %s AND EXCLUDED.score_breakdown <> '{}'::jsonb THEN EXCLUDED.score_breakdown ELSE country_impact_assessments.score_breakdown END;
            """,
            (
                article_id,
                code,
                str(impact.get("label") or "محايد"),
                impact.get("impact_level") or None,
                impact.get("impact_scope") or None,
                str(impact.get("rationale") or ""),
                str(impact.get("evidence") or ""),
                str(impact.get("confidence") or "منخفض"),
                score,
                Json(impact.get("score_breakdown") or {}),
                "label" in impact,
                "impact_level" in impact,
                "impact_scope" in impact,
                "rationale" in impact,
                "evidence" in impact,
                "confidence" in impact,
                "confidence_score" in impact,
                "score_breakdown" in impact,
            ),
        )
        inserted += 1
    return inserted


def _load_high_impact_alerts(
    cur: psycopg2.extensions.cursor,
    url_to_id: dict[str, int],
    alerts_path: Path = DEFAULT_ALERTS_JSON,
) -> int:
    """Upsert high-impact alerts JSON into PostgreSQL."""
    if not alerts_path.exists():
        return 0
    alerts = json.loads(alerts_path.read_text(encoding="utf-8"))
    if not isinstance(alerts, list):
        return 0
    loaded = 0
    for alert in alerts:
        url = alert.get("canonical_url")
        if not url:
            continue
        score = max(0, min(100, int(alert.get("confidence_score", 0))))
        cur.execute(
            """
            INSERT INTO high_impact_alerts (
                article_id,
                canonical_url,
                source_name,
                category,
                tone,
                title,
                impact_label,
                impact_level,
                impact_scope,
                alert_reason,
                confidence_score,
                rationale,
                evidence,
                published_at,
                alerted_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (canonical_url) DO UPDATE SET
                article_id = COALESCE(EXCLUDED.article_id, high_impact_alerts.article_id),
                source_name = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.source_name), ''), high_impact_alerts.source_name) ELSE high_impact_alerts.source_name END,
                category = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.category), ''), high_impact_alerts.category) ELSE high_impact_alerts.category END,
                tone = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.tone), ''), high_impact_alerts.tone) ELSE high_impact_alerts.tone END,
                title = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.title), ''), high_impact_alerts.title) ELSE high_impact_alerts.title END,
                impact_label = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.impact_label), ''), high_impact_alerts.impact_label) ELSE high_impact_alerts.impact_label END,
                impact_level = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.impact_level), ''), high_impact_alerts.impact_level) ELSE high_impact_alerts.impact_level END,
                impact_scope = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.impact_scope), ''), high_impact_alerts.impact_scope) ELSE high_impact_alerts.impact_scope END,
                alert_reason = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.alert_reason), ''), high_impact_alerts.alert_reason) ELSE high_impact_alerts.alert_reason END,
                confidence_score = CASE WHEN %s THEN EXCLUDED.confidence_score ELSE high_impact_alerts.confidence_score END,
                rationale = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.rationale), ''), high_impact_alerts.rationale) ELSE high_impact_alerts.rationale END,
                evidence = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.evidence), ''), high_impact_alerts.evidence) ELSE high_impact_alerts.evidence END,
                published_at = COALESCE(EXCLUDED.published_at, high_impact_alerts.published_at),
                alerted_at = COALESCE(EXCLUDED.alerted_at, high_impact_alerts.alerted_at);
            """,
            (
                url_to_id.get(url),
                url,
                alert.get("source_name") or "غير محدد",
                alert.get("category") or "أخبار عامة",
                alert.get("tone") or "غير محدد",
                alert.get("title") or "",
                alert.get("impact_label") or "محايد",
                alert.get("impact_level") or None,
                alert.get("impact_scope") or None,
                alert.get("alert_reason") or None,
                score,
                alert.get("rationale") or "",
                alert.get("evidence") or "",
                alert.get("published_at") or None,
                alert.get("alerted_at") or None,
                "source_name" in alert,
                "category" in alert,
                "tone" in alert,
                "title" in alert,
                "impact_label" in alert,
                "impact_level" in alert,
                "impact_scope" in alert,
                "alert_reason" in alert,
                "confidence_score" in alert,
                "rationale" in alert,
                "evidence" in alert,
            ),
        )
        loaded += 1
    return loaded


def _load_story_clusters(
    cur: psycopg2.extensions.cursor,
    url_to_id: dict[str, int],
    clusters_path: Path = DEFAULT_CLUSTERS_JSON,
) -> tuple[int, int]:
    """Sync cross-source story clusters and their member articles into PostgreSQL."""
    if not clusters_path.exists():
        return 0, 0
    clusters = json.loads(clusters_path.read_text(encoding="utf-8"))
    if not isinstance(clusters, list):
        return 0, 0

    clusters_loaded = 0
    cluster_articles_loaded = 0
    for cluster in clusters:
        cid = str(cluster.get("cluster_id") or "").strip()
        if not cid:
            continue
        score = max(0, min(100, int(cluster.get("confidence_score", 0))))
        cur.execute(
            """
            INSERT INTO story_clusters (
                cluster_id,
                main_title,
                category,
                summary,
                egypt_impact_label,
                confidence_score,
                latest_published_at,
                sources_count,
                unique_media_count
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (cluster_id) DO UPDATE SET
                main_title = COALESCE(NULLIF(BTRIM(EXCLUDED.main_title), ''), story_clusters.main_title),
                category = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.category), ''), story_clusters.category) ELSE story_clusters.category END,
                summary = COALESCE(NULLIF(BTRIM(EXCLUDED.summary), ''), story_clusters.summary),
                egypt_impact_label = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.egypt_impact_label), ''), story_clusters.egypt_impact_label) ELSE story_clusters.egypt_impact_label END,
                confidence_score = CASE WHEN EXCLUDED.confidence_score > 0 THEN EXCLUDED.confidence_score ELSE story_clusters.confidence_score END,
                latest_published_at = COALESCE(EXCLUDED.latest_published_at, story_clusters.latest_published_at),
                sources_count = GREATEST(story_clusters.sources_count, EXCLUDED.sources_count),
                unique_media_count = GREATEST(story_clusters.unique_media_count, EXCLUDED.unique_media_count),
                updated_at = NOW();
            """,
            (
                cid,
                cluster.get("main_title") or "",
                cluster.get("category") or "أخبار عامة",
                cluster.get("summary") or "",
                cluster.get("egypt_impact_label") or "محايد",
                score,
                cluster.get("latest_published_at") or None,
                int(cluster.get("sources_count", 1)),
                int(cluster.get("unique_media_count", 1)),
                "category" in cluster,
                "egypt_impact_label" in cluster,
            ),
        )
        clusters_loaded += 1

        for src in cluster.get("sources") or []:
            url = src.get("canonical_url")
            if not url:
                continue
            src_score = src.get("confidence_score")
            if src_score is not None:
                src_score = max(0, min(100, int(src_score)))
            cur.execute(
                """
                INSERT INTO story_cluster_articles (
                    cluster_id,
                    canonical_url,
                    article_id,
                    source_name,
                    title,
                    tone,
                    published_at,
                    egypt_label,
                    confidence_score
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (cluster_id, canonical_url) DO UPDATE SET
                    article_id = COALESCE(EXCLUDED.article_id, story_cluster_articles.article_id),
                    source_name = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.source_name), ''), story_cluster_articles.source_name) ELSE story_cluster_articles.source_name END,
                    title = COALESCE(NULLIF(BTRIM(EXCLUDED.title), ''), story_cluster_articles.title),
                    tone = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.tone), ''), story_cluster_articles.tone) ELSE story_cluster_articles.tone END,
                    published_at = COALESCE(EXCLUDED.published_at, story_cluster_articles.published_at),
                    egypt_label = COALESCE(NULLIF(BTRIM(EXCLUDED.egypt_label), ''), story_cluster_articles.egypt_label),
                    confidence_score = COALESCE(EXCLUDED.confidence_score, story_cluster_articles.confidence_score);
                """,
                (
                    cid,
                    url,
                    url_to_id.get(url),
                    src.get("source_name") or "غير محدد",
                    src.get("title") or "",
                    src.get("tone") or "غير محدد",
                    src.get("published_at") or None,
                    src.get("egypt_label"),
                    src_score,
                    "source_name" in src,
                    "tone" in src,
                ),
            )
            cluster_articles_loaded += 1
    return clusters_loaded, cluster_articles_loaded


def _load_daily_digest(
    cur: psycopg2.extensions.cursor,
    digest_path: Path = DEFAULT_DIGEST_JSON,
) -> int:
    """Upsert the latest daily digest snapshot into PostgreSQL."""
    if not digest_path.exists():
        return 0
    digest = json.loads(digest_path.read_text(encoding="utf-8"))
    generated_at = digest.get("generated_at_cairo")
    if not isinstance(digest, dict) or not generated_at:
        return 0
    cur.execute(
        """
        INSERT INTO daily_digests (
            generated_at_cairo,
            window_hours,
            articles_evaluated,
            digest_payload
        )
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (generated_at_cairo) DO UPDATE SET
            window_hours = CASE WHEN %s THEN EXCLUDED.window_hours ELSE daily_digests.window_hours END,
            articles_evaluated = CASE WHEN %s THEN EXCLUDED.articles_evaluated ELSE daily_digests.articles_evaluated END,
            digest_payload = CASE WHEN (EXCLUDED.digest_payload - 'generated_at_cairo') <> '{}'::jsonb THEN EXCLUDED.digest_payload ELSE daily_digests.digest_payload END;
        """,
        (
            generated_at,
            int(digest.get("window_hours", 24)),
            int(digest.get("articles_evaluated", 0)),
            Json(digest),
            "window_hours" in digest,
            "articles_evaluated" in digest,
        ),
    )
    return 1


def _upsert_event(
    cur: psycopg2.extensions.cursor,
    article_id: int,
    event_data: dict[str, Any] | None,
) -> tuple[int, int]:
    """Merge a structured event and add missing locations; absent input preserves stored data."""
    if not isinstance(event_data, dict) or not event_data.get("event_title"):
        return 0, 0

    cur.execute(
        """
        INSERT INTO article_events (
            article_id,
            event_title,
            event_description,
            event_type,
            action,
            event_status,
            event_date,
            expected_outcome,
            main_entities
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (article_id) DO UPDATE SET
            event_title = COALESCE(NULLIF(BTRIM(EXCLUDED.event_title), ''), article_events.event_title),
            event_description = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.event_description), ''), article_events.event_description) ELSE article_events.event_description END,
            event_type = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.event_type), ''), article_events.event_type) ELSE article_events.event_type END,
            action = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.action), ''), article_events.action) ELSE article_events.action END,
            event_status = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.event_status), ''), article_events.event_status) ELSE article_events.event_status END,
            event_date = COALESCE(EXCLUDED.event_date, article_events.event_date),
            expected_outcome = CASE WHEN %s THEN COALESCE(NULLIF(BTRIM(EXCLUDED.expected_outcome), ''), article_events.expected_outcome) ELSE article_events.expected_outcome END,
            main_entities = CASE WHEN %s AND EXCLUDED.main_entities <> '[]'::jsonb THEN EXCLUDED.main_entities ELSE article_events.main_entities END,
            updated_at = NOW()
        RETURNING id;
        """,
        (
            article_id,
            str(event_data.get("event_title") or ""),
            str(event_data.get("event_description") or ""),
            str(event_data.get("event_type") or "other"),
            str(event_data.get("action") or "reported"),
            str(event_data.get("event_status") or "reported"),
            event_data.get("event_date") or None,
            event_data.get("expected_outcome") or None,
            Json(event_data.get("main_entities") or []),
            "event_description" in event_data,
            "event_type" in event_data,
            "action" in event_data,
            "event_status" in event_data,
            "expected_outcome" in event_data,
            "main_entities" in event_data,
        ),
    )
    event_id = cur.fetchone()[0]

    locations_loaded = 0
    for loc in event_data.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        gov = loc.get("governorate") or None
        city = loc.get("city") or None
        if not gov and not city:
            continue
        cur.execute(
            """
            INSERT INTO event_locations (event_id, governorate, city)
            SELECT %s, %s, %s
            WHERE NOT EXISTS (
                SELECT 1 FROM event_locations
                WHERE event_id = %s
                  AND governorate IS NOT DISTINCT FROM %s
                  AND city IS NOT DISTINCT FROM %s
            );
            """,
            (event_id, gov, city, event_id, gov, city),
        )
        locations_loaded += cur.rowcount
    return 1, locations_loaded


def _replace_issues(
    cur: psycopg2.extensions.cursor,
    article_id: int,
    issues: list[dict[str, Any]],
) -> int:
    """Add issue facts by natural identity; an omitted issue never deletes stored data."""
    inserted = 0
    for iss in issues:
        if not isinstance(iss, dict):
            continue
        issue_type = str(iss.get("issue_type") or "").strip()
        issue_desc = str(iss.get("issue_description") or "").strip()
        if not issue_type or not issue_desc:
            continue
        cur.execute(
            """
            INSERT INTO article_issues (
                article_id,
                sector,
                issue_type,
                issue_description,
                governorate_name,
                severity,
                evidence
            )
            SELECT %s, %s, %s, %s, %s, %s, %s
            WHERE NOT EXISTS (
                SELECT 1 FROM article_issues
                WHERE article_id = %s
                  AND issue_type = %s
                  AND issue_description = %s
                  AND sector IS NOT DISTINCT FROM %s
                  AND governorate_name IS NOT DISTINCT FROM %s
            );
            """,
            (
                article_id,
                iss.get("sector") or None,
                issue_type,
                issue_desc,
                iss.get("governorate_name") or None,
                iss.get("severity") or "متوسط",
                iss.get("evidence") or None,
                article_id,
                issue_type,
                issue_desc,
                iss.get("sector") or None,
                iss.get("governorate_name") or None,
            ),
        )
        inserted += cur.rowcount
    return inserted


def _load_llm_failures(
    cur: psycopg2.extensions.cursor,
    failures_path: Path = DEFAULT_FAILURES_JSON,
) -> int:
    """Sync persistent LLM failures log into PostgreSQL."""
    if not failures_path.exists():
        return 0
    failures = json.loads(failures_path.read_text(encoding="utf-8"))
    if not isinstance(failures, list) or not failures:
        return 0
    cur.execute(
        """
        SELECT EXISTS (
            SELECT 1 FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'llm_failures' AND column_name = 'failure_key'
        );
        """
    )
    failure_key_available = bool(cur.fetchone()[0])
    loaded = 0
    for item in failures:
        if not isinstance(item, dict) or not item.get("canonical_url"):
            continue
        values = (
            item["canonical_url"],
            item.get("source_name") or None,
            item.get("title") or None,
            item.get("error_type") or "Error",
            item.get("error_message") or "",
            item.get("prompt_version") or None,
            item.get("failed_at") or None,
        )
        failure_key = hashlib.sha256(
            json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if failure_key_available:
            cur.execute(
                """
                INSERT INTO llm_failures (
                    canonical_url, source_name, title, error_type, error_message, prompt_version, failed_at, failure_key
                )
                VALUES (%s, %s, %s, %s, %s, %s, COALESCE(%s, NOW()), %s)
                ON CONFLICT (failure_key) WHERE failure_key IS NOT NULL DO NOTHING;
                """,
                (*values, failure_key),
            )
        else:
            cur.execute(
                """
                INSERT INTO llm_failures (
                    canonical_url, source_name, title, error_type, error_message, prompt_version, failed_at
                )
                SELECT %s, %s, %s, %s, %s, %s, COALESCE(%s, NOW())
                WHERE NOT EXISTS (
                    SELECT 1 FROM llm_failures
                    WHERE canonical_url = %s
                      AND source_name IS NOT DISTINCT FROM %s
                      AND title IS NOT DISTINCT FROM %s
                      AND error_type = %s
                      AND error_message = %s
                      AND prompt_version IS NOT DISTINCT FROM %s
                      AND (%s IS NULL OR failed_at IS NOT DISTINCT FROM %s)
                );
                """,
                (*values, *values[:6], values[6], values[6]),
            )
        loaded += cur.rowcount
    return loaded


def load_gold_articles_to_postgres(
    gold_json_path: str | Path = DEFAULT_GOLD_JSON,
    schema_path: str | Path = DEFAULT_SCHEMA_SQL,
    *,
    db_config: dict[str, Any],
    alerts_json_path: str | Path = DEFAULT_ALERTS_JSON,
    clusters_json_path: str | Path = DEFAULT_CLUSTERS_JSON,
    digest_json_path: str | Path = DEFAULT_DIGEST_JSON,
    failures_json_path: str | Path = DEFAULT_FAILURES_JSON,
) -> dict[str, Any]:
    """Atomically merge Gold outputs into the explicitly supplied PostgreSQL target.

    Existing values are updated only when incoming values are populated. Omitted
    child rows are retained; this is a merge, never a snapshot replacement.
    """
    gold_path = Path(gold_json_path)
    if gold_path == DEFAULT_GOLD_JSON:
        gold_path = resolve_existing_gold_articles_path(GOLD_DIR)
    if not gold_path.exists():
        return {
            "articles_upserted": 0,
            "entities_loaded": 0,
            "impacts_loaded": 0,
            "events_loaded": 0,
            "event_locations_loaded": 0,
            "alerts_loaded": 0,
            "clusters_loaded": 0,
            "cluster_articles_loaded": 0,
            "digests_loaded": 0,
        }

    articles = json.loads(gold_path.read_text(encoding="utf-8"))
    if not isinstance(articles, list) or not articles:
        return {
            "articles_upserted": 0,
            "entities_loaded": 0,
            "impacts_loaded": 0,
            "events_loaded": 0,
            "event_locations_loaded": 0,
            "alerts_loaded": 0,
            "clusters_loaded": 0,
            "cluster_articles_loaded": 0,
            "digests_loaded": 0,
        }

    if not isinstance(db_config, dict) or not all(db_config.get(k) for k in ("host", "port", "dbname", "user")):
        raise ValueError("An explicit host, port, dbname, and user are required for Gold loading")
    conn = psycopg2.connect(**db_config, connect_timeout=10)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(%s, %s);", GOLD_LOAD_LOCK_KEYS)
        ensure_schema(conn, Path(schema_path))
        articles_upserted = 0
        entities_loaded = 0
        impacts_loaded = 0
        events_loaded = 0
        event_locations_loaded = 0
        issues_loaded = 0
        url_to_id: dict[str, int] = {}

        with conn.cursor() as cur:
            source_docs_enabled = _source_documents_available(cur)
            for article in articles:
                url = article.get("canonical_url")
                if not url:
                    continue
                source_document_id = (
                    _upsert_source_document(cur, article) if source_docs_enabled else None
                )
                article_id = _upsert_article(cur, article, source_document_id)
                url_to_id[url] = article_id
                entities_loaded += _replace_entities(cur, article_id, article.get("entities") or [])
                impacts_loaded += _replace_country_impacts(
                    cur, article_id, article.get("country_impacts") or []
                )
                ev_cnt, loc_cnt = _upsert_event(cur, article_id, article.get("event"))
                events_loaded += ev_cnt
                event_locations_loaded += loc_cnt
                issues_loaded += _replace_issues(cur, article_id, article.get("issues") or [])
                articles_upserted += 1

            alerts_loaded = _load_high_impact_alerts(cur, url_to_id, Path(alerts_json_path))
            clusters_loaded, cluster_articles_loaded = _load_story_clusters(cur, url_to_id, Path(clusters_json_path))
            digests_loaded = _load_daily_digest(cur, Path(digest_json_path))
            failures_loaded = _load_llm_failures(cur, Path(failures_json_path))

        conn.commit()
        rag_stats = {"chunks_embedded": 0}
        try:
            from src.rag_engine import sync_rag_chunks_and_embeddings

            rag_stats = sync_rag_chunks_and_embeddings(batch_limit=200, db_config=db_config)
        except Exception as exc:
            rag_stats = {"chunks_embedded": 0, "sync_error": str(exc)[:500]}
        return {
            "articles_upserted": articles_upserted,
            "entities_loaded": entities_loaded,
            "impacts_loaded": impacts_loaded,
            "events_loaded": events_loaded,
            "event_locations_loaded": event_locations_loaded,
            "issues_loaded": issues_loaded,
            "alerts_loaded": alerts_loaded,
            "clusters_loaded": clusters_loaded,
            "cluster_articles_loaded": cluster_articles_loaded,
            "digests_loaded": digests_loaded,
            "failures_loaded": failures_loaded,
            "rag_chunks_embedded": rag_stats.get("chunks_embedded", 0),
            "rag_sync_error": rag_stats.get("sync_error", ""),
        }
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Gold data into an explicitly selected PostgreSQL database")
    parser.add_argument("--db-host", required=True)
    parser.add_argument("--db-port", type=int, required=True)
    parser.add_argument("--db-name", required=True)
    parser.add_argument("--db-user", required=True)
    parser.add_argument("--gold-json", type=Path, default=DEFAULT_GOLD_JSON)
    args = parser.parse_args()
    target = {
        "host": args.db_host,
        "port": args.db_port,
        "dbname": args.db_name,
        "user": args.db_user,
        "password": getpass.getpass("Database password (input hidden): "),
    }
    stats = load_gold_articles_to_postgres(args.gold_json, db_config=target)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
