"""Keyword loading, extraction, normalization and checkpoint persistence.

The automatic collector must not depend on a live chatbot question. It uses a
small predefined Arabic news vocabulary plus named entities extracted from the
newest newspaper articles, then persists the merged, normalized list in
PostgreSQL so every Airflow run reuses the same state.
"""
from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from src.db_loader import get_db_config
from src.youtube_auto_config import AutoCollectionConfig

logger = logging.getLogger("egypt_news.youtube_keywords")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "sql" / "youtube_auto_schema.sql"

PREDEFINED_KEYWORDS: tuple[tuple[str, int, float], ...] = (
    ("أخبار مصر", 10, 0.90),
    ("الحكومة المصرية", 15, 0.85),
    ("مجلس النواب", 20, 0.80),
    ("الاقتصاد المصري", 20, 0.80),
    ("الجنيه المصري", 25, 0.75),
    ("وزارة الصحة", 25, 0.75),
    ("وزارة التربية والتعليم", 30, 0.65),
    ("وزارة الداخلية", 30, 0.65),
    ("القوات المسلحة", 30, 0.65),
    ("الرئاسة المصرية", 25, 0.75),
    ("العلاقات المصرية", 35, 0.60),
    ("قطاع غزة", 20, 0.80),
    ("الأمن الغذائي", 35, 0.60),
    ("الطاقة والكهرباء", 30, 0.70),
    ("مياه النيل", 25, 0.80),
    ("سد النهضة", 25, 0.80),
    ("السياحة في مصر", 35, 0.60),
    ("الاستثمار في مصر", 35, 0.60),
    ("البورصة المصرية", 35, 0.60),
    ("التضخم في مصر", 30, 0.70),
)

_ALLOWED_ENTITY_TYPES = {
    "شخص", "مؤسسة", "دولة", "مكان", "مشروع", "كيان",
    "person", "organization", "country", "place", "project", "entity",
}

_GENERIC_KEYWORDS = {
    "مصر", "اليوم", "أمس", "غدا", "الآن", "هذا", "هذه", "ذلك", "التي", "الذي",
    "قال", "أكد", "أعلن", "شهد", "كشف", "أشار", "أوضح", "بيان", "خبر", "أخبار",
    "فيديو", "صورة", "تفاصيل", "عاجل", "متابعة", "المزيد", "هنا", "هناك",
    "egypt", "news", "video", "today", "yesterday", "update", "breaking",
}

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NON_WORD_RE = re.compile(r"[^\w\u0600-\u06FF]+", re.UNICODE)
_SPACE_RE = re.compile(r"\s+", re.UNICODE)


def normalize_keyword(value: Any) -> str:
    """Normalize Arabic/Latin text for deduplication and matching only."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = _ARABIC_DIACRITICS_RE.sub("", text)
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
        .replace("ة", "ه")
    )
    text = _NON_WORD_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip().casefold()
    return text


def keyword_tokens(value: Any) -> list[str]:
    normalized = normalize_keyword(value)
    if not normalized:
        return []
    return [token for token in normalized.split(" ") if len(token) >= 2]


def _is_relevant_keyword(keyword: str, *, entity_type: str | None = None) -> bool:
    raw = _SPACE_RE.sub(" ", str(keyword or "")).strip()
    normalized = normalize_keyword(raw)
    if len(raw) < 3 or len(raw) > 80 or not normalized:
        return False
    if normalized in _GENERIC_KEYWORDS:
        return False
    if normalized.isdigit():
        return False
    if not any(ch.isalpha() for ch in raw):
        return False
    if entity_type and entity_type not in _ALLOWED_ENTITY_TYPES:
        return False
    tokens = keyword_tokens(normalized)
    if not tokens:
        return False
    if len(tokens) == 1 and len(tokens[0]) < 3:
        return False
    return True


def ensure_auto_schema(db_config: Mapping[str, Any] | None = None) -> None:
    """Create the additive automatic-collection tables when missing."""
    script = SCHEMA_PATH.read_text(encoding="utf-8")
    statements = [statement.strip() for statement in script.split(";") if statement.strip()]
    with psycopg2.connect(
        **dict(db_config or get_db_config()), cursor_factory=RealDictCursor, connect_timeout=10
    ) as conn:
        conn.set_client_encoding("UTF8")
        with conn.cursor() as cur:
            for statement in statements:
                cur.execute(statement)
        conn.commit()


def _connect(db_config: Mapping[str, Any] | None = None):
    conn = psycopg2.connect(
        **dict(db_config or get_db_config()), cursor_factory=RealDictCursor, connect_timeout=10
    )
    conn.set_client_encoding("UTF8")
    return conn


def seed_predefined_keywords(
    *, db_config: Mapping[str, Any] | None = None
) -> int:
    """Insert/update the curated vocabulary without duplicating user edits."""
    rows = [
        (keyword, normalize_keyword(keyword), "ar", "predefined", weight, priority)
        for keyword, priority, weight in PREDEFINED_KEYWORDS
    ]
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            for keyword, normalized, language, source, weight, priority in rows:
                cur.execute(
                    """INSERT INTO youtube_collection_keywords
                         (keyword, normalized_keyword, language, source, weight, priority, metadata)
                       VALUES (%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (normalized_keyword, source) DO UPDATE SET
                         keyword=EXCLUDED.keyword,
                         language=EXCLUDED.language,
                         weight=GREATEST(youtube_collection_keywords.weight, EXCLUDED.weight),
                         priority=LEAST(youtube_collection_keywords.priority, EXCLUDED.priority),
                         enabled=TRUE,
                         updated_at=NOW()""",
                    (
                        keyword, normalized, language, source, weight, priority,
                        Json({"seeded": True, "category": "predefined"}),
                    ),
                )
        conn.commit()
    return len(rows)


def extract_keywords_from_articles(
    *,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Extract frequent named entities from recently collected newspapers."""
    config = config or AutoCollectionConfig.from_env()
    current = now or datetime.now(timezone.utc)
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT ae.entity_name,
                          ae.entity_type,
                          COUNT(*) AS mentions,
                          COUNT(DISTINCT ae.article_id) AS articles,
                          MAX(aa.published_at) AS latest_published_at
                   FROM article_entities ae
                   JOIN analyzed_articles aa ON aa.id = ae.article_id
                   WHERE aa.published_at >= NOW() - make_interval(days => %s)
                     AND aa.source_name IS DISTINCT FROM 'youtube'
                     AND ae.entity_name IS NOT NULL
                     AND BTRIM(ae.entity_name) <> ''
                   GROUP BY ae.entity_name, ae.entity_type
                   ORDER BY articles DESC, mentions DESC, latest_published_at DESC
                   LIMIT %s""",
                (config.article_lookback_days, max(1, config.max_extracted_keywords * 8)),
            )
            rows = [dict(row) for row in cur.fetchall()]

        inserted = 0
        updated = 0
        considered = 0
        samples: list[dict[str, Any]] = []
        with conn.cursor() as cur:
            for row in rows:
                if inserted + updated >= config.max_extracted_keywords:
                    break
                considered += 1
                entity_name = str(row.get("entity_name") or "").strip()
                entity_type = str(row.get("entity_type") or "").strip()
                mentions = int(row.get("mentions") or 0)
                articles = int(row.get("articles") or 0)
                if not _is_relevant_keyword(entity_name, entity_type=entity_type):
                    continue
                if mentions < config.min_entity_frequency and entity_type not in {
                    "دولة", "مؤسسة", "مشروع", "country", "organization", "project",
                }:
                    continue
                latest = row.get("latest_published_at")
                recency_bonus = 0.0
                if isinstance(latest, datetime):
                    age_hours = max(0.0, (current - latest.astimezone(timezone.utc)).total_seconds() / 3600)
                    recency_bonus = 0.12 if age_hours <= 24 else (0.06 if age_hours <= 72 else 0.0)
                weight = min(
                    0.95,
                    0.20 + 0.12 * math.log1p(mentions) + 0.05 * math.log1p(articles) + recency_bonus,
                )
                priority = max(20, 70 - min(40, articles * 3 + mentions * 2))
                normalized = normalize_keyword(entity_name)
                metadata = {
                    "extracted_from": "article_entities",
                    "entity_type": entity_type,
                    "mentions": mentions,
                    "articles": articles,
                    "latest_published_at": latest.isoformat() if isinstance(latest, datetime) else None,
                    "lookback_days": config.article_lookback_days,
                }
                cur.execute(
                    "SELECT id FROM youtube_collection_keywords WHERE normalized_keyword=%s LIMIT 1",
                    (normalized,),
                )
                existing = cur.fetchone()
                if existing:
                    cur.execute(
                        """UPDATE youtube_collection_keywords SET
                             weight=GREATEST(weight, %s),
                             priority=LEAST(priority, %s),
                             enabled=TRUE,
                             metadata=metadata || %s::jsonb,
                             updated_at=NOW()
                           WHERE id=%s""",
                        (weight, priority, json.dumps(metadata, ensure_ascii=False), existing["id"]),
                    )
                    updated += 1
                else:
                    cur.execute(
                        """INSERT INTO youtube_collection_keywords
                             (keyword, normalized_keyword, language, source, weight, priority, metadata)
                           VALUES (%s,%s,'ar','article_extraction',%s,%s,%s)
                           ON CONFLICT (normalized_keyword, source) DO UPDATE SET
                             weight=GREATEST(youtube_collection_keywords.weight, EXCLUDED.weight),
                             priority=LEAST(youtube_collection_keywords.priority, EXCLUDED.priority),
                             metadata=youtube_collection_keywords.metadata || EXCLUDED.metadata,
                             updated_at=NOW()""",
                        (entity_name, normalized, weight, priority,
                         Json(metadata)),
                    )
                    inserted += 1
                if len(samples) < 10:
                    samples.append({
                        "keyword": entity_name,
                        "entity_type": entity_type,
                        "mentions": mentions,
                        "articles": articles,
                        "weight": round(weight, 4),
                        "priority": priority,
                    })
        conn.commit()
    return {
        "considered": considered,
        "inserted": inserted,
        "updated": updated,
        "samples": samples,
        "lookback_days": config.article_lookback_days,
    }


def select_keywords_for_run(
    *,
    limit: int,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Select least-recently-used keywords, honoring cooldown and priority."""
    config = config or AutoCollectionConfig.from_env()
    current = now or datetime.now(timezone.utc)
    cutoff = current - timedelta(hours=config.keyword_cooldown_hours)
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, keyword, normalized_keyword, language, source,
                          weight, priority, usage_count, last_used_at
                   FROM youtube_collection_keywords
                   WHERE enabled
                   ORDER BY priority ASC, weight DESC, last_used_at ASC NULLS FIRST,
                            usage_count ASC, id ASC"""
            )
            rows = [dict(row) for row in cur.fetchall()]
            eligible: list[dict[str, Any]] = []
            cooled: list[dict[str, Any]] = []
            for row in rows:
                last_used = row.get("last_used_at")
                if last_used is None or last_used < cutoff:
                    eligible.append(row)
                else:
                    cooled.append(row)
            selected = eligible[: max(0, limit)]
            if len(selected) < limit:
                selected.extend(cooled[: max(0, limit - len(selected))])
            for row in selected:
                cur.execute(
                    """UPDATE youtube_collection_keywords SET
                         last_used_at=NOW(),
                         usage_count=usage_count + 1,
                         updated_at=NOW()
                       WHERE id=%s""",
                    (row["id"],),
                )
        conn.commit()
    return [
        {
            "id": row["id"],
            "keyword": row["keyword"],
            "normalized_keyword": row["normalized_keyword"],
            "language": row.get("language") or "ar",
            "source": row.get("source") or "predefined",
            "weight": float(row.get("weight") or 0.0),
            "priority": int(row.get("priority") or 100),
        }
        for row in selected
    ]


def checkpoint_key(normalized_keyword: str) -> str:
    return normalize_keyword(normalized_keyword) or "unknown"


def load_checkpoint(
    normalized_keyword: str, *, db_config: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM youtube_discovery_checkpoints WHERE keyword_key=%s",
                (checkpoint_key(normalized_keyword),),
            )
            row = cur.fetchone()
    return dict(row) if row else None


def compute_window(
    checkpoint: Mapping[str, Any] | None,
    *,
    mode: str,
    config: AutoCollectionConfig,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute the incremental or historical publishedAfter/Before window."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    floor = current - timedelta(days=config.historical_days)
    last_success = None
    if checkpoint:
        raw = checkpoint.get("last_successful_published_at")
        if isinstance(raw, datetime):
            last_success = raw.astimezone(timezone.utc)
        elif raw:
            try:
                last_success = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                if last_success.tzinfo is None:
                    last_success = last_success.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                last_success = None
    if mode == "historical" or last_success is None:
        start = floor
        reason = "historical_window"
    else:
        start = last_success - timedelta(hours=config.incremental_overlap_hours)
        if start < floor:
            start = floor
        reason = "incremental_window"
    end = current
    if start >= end:
        start = end - timedelta(hours=1)
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "published_after": start.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "published_before": end.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "reason": reason,
        "last_successful_published_at": last_success.isoformat() if last_success else None,
    }


def record_checkpoint_success(
    normalized_keyword: str,
    *,
    window_start: datetime | str,
    window_end: datetime | str,
    run_id: str,
    db_config: Mapping[str, Any] | None = None,
) -> None:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO youtube_discovery_checkpoints
                     (keyword_key, last_successful_published_at, last_run_at, last_run_id,
                      last_window_start, last_window_end, failure_count, last_error, updated_at)
                   VALUES (%s,%s,NOW(),%s,%s,%s,0,NULL,NOW())
                   ON CONFLICT (keyword_key) DO UPDATE SET
                     last_successful_published_at=EXCLUDED.last_successful_published_at,
                     last_run_at=NOW(),
                     last_run_id=EXCLUDED.last_run_id,
                     last_window_start=EXCLUDED.last_window_start,
                     last_window_end=EXCLUDED.last_window_end,
                     failure_count=0,
                     last_error=NULL,
                     updated_at=NOW()""",
                (
                    checkpoint_key(normalized_keyword),
                    _parse_iso(window_end),
                    run_id,
                    _parse_iso(window_start),
                    _parse_iso(window_end),
                ),
            )
        conn.commit()


def record_checkpoint_failure(
    normalized_keyword: str,
    *,
    error: str,
    db_config: Mapping[str, Any] | None = None,
) -> None:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO youtube_discovery_checkpoints
                     (keyword_key, failure_count, last_error, last_run_at, updated_at)
                   VALUES (%s,1,%s,NOW(),NOW())
                   ON CONFLICT (keyword_key) DO UPDATE SET
                     failure_count=youtube_discovery_checkpoints.failure_count + 1,
                     last_error=EXCLUDED.last_error,
                     last_run_at=NOW(),
                     updated_at=NOW()""",
                (checkpoint_key(normalized_keyword), str(error)[:1000]),
            )
        conn.commit()


def list_keywords(
    *, limit: int = 100, db_config: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, keyword, normalized_keyword, language, source, weight,
                          priority, enabled, usage_count, last_used_at, metadata,
                          created_at, updated_at
                   FROM youtube_collection_keywords
                   ORDER BY enabled DESC, priority ASC, weight DESC, id ASC
                   LIMIT %s""",
                (max(1, min(500, limit)),),
            )
            rows = [dict(row) for row in cur.fetchall()]
    return [_jsonable(row) for row in rows]


def _parse_iso(value: datetime | str | None) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


__all__ = [
    "PREDEFINED_KEYWORDS",
    "checkpoint_key",
    "compute_window",
    "ensure_auto_schema",
    "extract_keywords_from_articles",
    "keyword_tokens",
    "list_keywords",
    "load_checkpoint",
    "normalize_keyword",
    "record_checkpoint_failure",
    "record_checkpoint_success",
    "seed_predefined_keywords",
    "select_keywords_for_run",
]
