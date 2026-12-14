"""FastAPI backend serving live Egypt News Gold data & 3D Globe UI."""

from __future__ import annotations

import sys
import hashlib
import json
import logging
import mimetypes
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import psycopg2
from psycopg2.extras import RealDictCursor
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Windows can map .js to text/plain in the registry, which makes browsers
# refuse to execute the local UI bundle. Register the web MIME types explicitly.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db_loader import get_db_config
from src.public_transcript_pipeline import (
    get_acquisition_status as get_public_acquisition_status,
    get_transcript_inspection as get_public_transcript_inspection,
    run_public_acquisition,
)
from src.youtube_dashboard import build_youtube_overview
from src.youtube_metadata_search import search_cached_youtube_metadata
from src.youtube_pilot_status import build_pilot_status
from src.youtube_registry_store import (
    acquisition_summary as youtube_acquisition_summary,
    channel_summary as youtube_channel_summary,
    gap_report as youtube_gap_report,
    get_acquisition as get_youtube_acquisition,
    get_channel as get_youtube_channel,
    list_channels as list_youtube_channels,
    list_discovery as list_youtube_discovery,
    list_policies as list_youtube_policies,
)
from api.chat_sessions import (
    ConversationLimitReached,
    ConversationNotFound,
    IdempotencyConflict,
    abort_question,
    complete_question,
    conversation_state,
    create_conversation,
    get_conversation,
    start_question,
)

WEB_DIR = PROJECT_ROOT / "web"

# Real lat/lon coordinates for all 27 official Egyptian governorates
GOVERNORATES_COORDS: dict[str, tuple[float, float]] = {
    "القاهرة": (30.0444, 31.2357),
    "الجيزة": (30.0131, 31.2089),
    "الإسكندرية": (31.2001, 29.9187),
    "الدقهلية": (31.0409, 31.3785),
    "البحر الأحمر": (27.2579, 33.8116),
    "البحيرة": (31.0379, 30.4726),
    "الفيوم": (29.3084, 30.8428),
    "الغربية": (30.7865, 31.0004),
    "الإسماعيلية": (30.5965, 32.2715),
    "المنوفية": (30.5526, 31.0090),
    "المنيا": (28.0871, 30.7618),
    "القليوبية": (30.4660, 31.1848),
    "الوادي الجديد": (25.4514, 30.5463),
    "السويس": (29.9668, 32.5498),
    "أسوان": (24.0889, 32.8998),
    "أسيوط": (27.1809, 31.1837),
    "بني سويف": (29.0661, 31.0994),
    "بورسعيد": (31.2653, 32.3019),
    "دمياط": (31.4175, 31.8144),
    "الشرقية": (30.5877, 31.5020),
    "جنوب سيناء": (28.2364, 33.6254),
    "كفر الشيخ": (31.1107, 30.9388),
    "مطروح": (31.3543, 27.2373),
    "الأقصر": (25.6872, 32.6396),
    "قنا": (26.1551, 32.7160),
    "شمال سيناء": (31.1321, 33.8033),
    "سوهاج": (26.5569, 31.6948),
}

app = FastAPI(title="Egypt News Intelligence & Globe UI", version="1.0.0")


def _cors_allowed_origins() -> list[str]:
    """Restrict browser origins; the UI is served from the same API host."""
    raw = str(os.environ.get("CORS_ALLOWED_ORIGINS", "")).strip()
    if raw:
        return [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:8080",
        "http://localhost:8080",
    ]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://unpkg.com https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: https:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


_RATE_LIMIT_BUCKETS: dict[str, list[float]] = {}
_RATE_LIMITED_POST_PREFIXES = (
    "/api/rag/ask",
    "/api/rag/conversations",
    "/api/rag/discovery/approve",
    "/api/rag/sync",
    "/api/youtube/acquisition/",
)
_BLOCKED_STATIC_PATTERNS = (".backup", ".mojibake-backup", "index.repaired.html")


def _check_rate_limit(client_ip: str, path: str) -> bool:
    """Return True if request is allowed under the sliding 60-second window."""
    try:
        limit = int(os.environ.get("API_RATE_LIMIT_PER_MIN", "120"))
    except ValueError:
        limit = 120
    if limit <= 0:
        return True
    now = time.monotonic()
    bucket_key = f"{client_ip}:{path.split('?', 1)[0]}"
    stamps = [ts for ts in _RATE_LIMIT_BUCKETS.get(bucket_key, []) if now - ts < 60.0]
    if len(stamps) >= limit:
        _RATE_LIMIT_BUCKETS[bucket_key] = stamps
        return False
    stamps.append(now)
    _RATE_LIMIT_BUCKETS[bucket_key] = stamps
    return True


def _verify_admin_token_if_configured(request: Request | None) -> None:
    expected = str(os.environ.get("EGYPT_NEWS_ADMIN_TOKEN") or "").strip()
    if not expected:
        return
    provided = ""
    if request is not None:
        provided = str(request.headers.get("x-admin-token") or "").strip()
    if not provided or provided != expected:
        raise HTTPException(status_code=403, detail="غير مصرح بتنفيذ هذه العملية الإدارية.")


@app.middleware("http")
async def _security_headers(request: Request, call_next):
    """Block cross-site state-changing posts, exposed static backups, and add baseline headers.

    The app has no session cookie, so the main CSRF risk is a hostile page
    silently submitting a simple form POST to a costly YouTube endpoint. Browsers
    attach ``Origin`` to those requests; reject any origin outside the explicit
    allow-list. Non-browser clients without an Origin header keep working.
    """
    path_lower = request.url.path.lower()
    if path_lower.startswith("/static/") and any(pat in path_lower for pat in _BLOCKED_STATIC_PATTERNS):
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") not in _cors_allowed_origins():
            return JSONResponse(
                status_code=403,
                content={"detail": "طلب غير مسموح من مصدر خارجي."},
            )
        if request.method == "POST" and any(path_lower.startswith(p) for p in _RATE_LIMITED_POST_PREFIXES):
            client_ip = request.client.host if request.client else "local"
            if not _check_rate_limit(client_ip, path_lower):
                return JSONResponse(
                    status_code=429,
                    content={"detail": "تم تجاوز الحد المسموح للطلبات مؤقتًا. يرجى المحاولة بعد دقيقة."},
                )
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(), camera=(), microphone=()")
    response.headers.setdefault("Content-Security-Policy", _CSP)
    return response

logger = logging.getLogger("egypt_news.api")


@app.on_event("startup")
def _log_runtime_configuration() -> None:
    """Log the active runtime target without exposing credentials."""
    from src.youtube_on_demand_config import OnDemandDiscoveryConfig

    try:
        db = get_db_config()
        discovery = OnDemandDiscoveryConfig.from_env()
        logger.info(
            "runtime_config db=%s:%s/%s discovery_enabled=%s youtube_key=%s allow_cohere=%s",
            db.get("host"),
            db.get("port"),
            db.get("dbname"),
            discovery.enabled,
            "set" if os.environ.get("YOUTUBE_API_KEY") else "missing",
            discovery.allow_cohere,
        )
    except Exception:
        logger.exception("Could not log runtime configuration")


def _get_conn():
    """Open a PostgreSQL connection with a short bounded retry.

    PostgreSQL occasionally refuses a connection while it is recycling a
    backend under load. A single transient timeout should not surface as a
    failed chat request, so retry twice with exponential backoff before
    raising the original error.
    """
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            return psycopg2.connect(
                **get_db_config(),
                cursor_factory=RealDictCursor,
                connect_timeout=10,
            )
        except psycopg2.OperationalError as exc:
            last_error = exc
            if attempt == 2:
                raise
            time.sleep(0.5 * (2**attempt))
    raise last_error  # pragma: no cover - unreachable


_LOCAL_PATH_KEYS = {"audio_path", "audio_dir", "audio_source", "stored_path", "transcript_path"}
_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"'<>]+")
_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9:/])/(?:opt|home|var|tmp|srv|etc|root|Users)/[^\s\"'<>]+")


def _basename(value: str) -> str:
    return str(value).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _redact_paths(value: str) -> str:
    cleaned = _WINDOWS_PATH_RE.sub(lambda match: _basename(match.group(0)), value)
    return _POSIX_PATH_RE.sub(lambda match: _basename(match.group(0)), cleaned)


def _public_payload(value: Any) -> Any:
    """Remove server filesystem paths from API responses.

    Acquisition records persist absolute media paths for local retries. Clients
    only need to know that retained audio exists, not the server's directory
    layout or user name.
    """
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if key in _LOCAL_PATH_KEYS:
                # Never echo the key itself, even when its stored value is empty.
                if item:
                    cleaned["audio_retained"] = True
                    cleaned["audio_reference"] = _basename(str(item))
                continue
            cleaned[key] = _public_payload(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_public_payload(item) for item in value]
    if isinstance(value, str):
        return _redact_paths(value)
    return value



@app.get("/")
def serve_index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM eligible_gold_articles) AS total_articles,
                (SELECT COUNT(*) FROM article_events ae JOIN eligible_gold_articles aa ON aa.id = ae.article_id) AS total_events,
                (SELECT COUNT(*) FROM article_issues ai JOIN eligible_gold_articles aa ON aa.id = ai.article_id) AS total_issues,
                (SELECT COUNT(*) FROM high_impact_alerts hia WHERE EXISTS (SELECT 1 FROM eligible_gold_articles aa WHERE aa.canonical_url = hia.canonical_url)) AS total_alerts,
                (SELECT COUNT(DISTINCT sc.cluster_id) FROM story_clusters sc JOIN story_cluster_articles ca ON ca.cluster_id = sc.cluster_id JOIN eligible_gold_articles aa ON aa.id = ca.article_id WHERE sc.unique_media_count > 1) AS multi_source_clusters,
                (SELECT COUNT(*) FROM article_entities ae JOIN eligible_gold_articles aa ON aa.id = ae.article_id) AS total_entities;
            """
        )
        counts = dict(cur.fetchone() or {})

        cur.execute(
            """
            SELECT category, COUNT(*) AS count
            FROM eligible_gold_articles
            GROUP BY category
            ORDER BY count DESC;
            """
        )
        categories = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT source_name, COUNT(*) AS count
            FROM eligible_gold_articles
            GROUP BY source_name
            ORDER BY count DESC;
            """
        )
        sources = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT generated_at_cairo, window_hours, articles_evaluated, digest_payload
            FROM daily_digests
            ORDER BY generated_at_cairo DESC
            LIMIT 1;
            """
        )
        digest_row = cur.fetchone()
        latest_digest = dict(digest_row) if digest_row else None

    return {
        "counts": counts,
        "categories": categories,
        "sources": sources,
        "latest_digest": latest_digest,
    }


@app.get("/api/high-impact")
def get_high_impact(
    limit: int = Query(default=500, ge=1, le=5000),
    label: str | None = Query(default=None),
    only_new_logic: bool = Query(default=False),
) -> dict[str, Any]:
    clauses = []
    params: list[Any] = []
    if label:
        clauses.append("hia.impact_label = %s")
        params.append(label)
    if only_new_logic:
        clauses.append("hia.alert_reason IS NOT NULL")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                hia.id,
                hia.canonical_url,
                hia.source_name,
                hia.category,
                hia.tone,
                hia.title,
                hia.impact_label,
                hia.impact_level,
                hia.impact_scope,
                hia.alert_reason,
                hia.confidence_score,
                hia.rationale,
                hia.evidence,
                hia.published_at,
                hia.alerted_at
            FROM high_impact_alerts hia
            JOIN eligible_gold_articles aa ON aa.canonical_url = hia.canonical_url
            {where_sql}
            ORDER BY hia.published_at DESC NULLS LAST, hia.confidence_score DESC
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"count": len(rows), "alerts": rows}


@app.get("/api/governorates")
def get_governorates_summary() -> dict[str, Any]:
    """Return all 27 Egyptian governorates with live news/events/issues counts."""
    gov_names = list(GOVERNORATES_COORDS.keys())
    stats: dict[str, dict[str, Any]] = {
        name: {
            "name": name,
            "lat": lat,
            "lon": lon,
            "articles_count": 0,
            "events_count": 0,
            "issues_count": 0,
        }
        for name, (lat, lon) in GOVERNORATES_COORDS.items()
    }

    with _get_conn() as conn, conn.cursor() as cur:
        # 1. Events per governorate
        cur.execute(
            """
            SELECT el.governorate, COUNT(DISTINCT el.event_id) AS cnt
            FROM event_locations el
            JOIN article_events ae ON ae.id = el.event_id
            JOIN eligible_gold_articles aa ON aa.id = ae.article_id
            WHERE el.governorate = ANY(%s)
            GROUP BY governorate;
            """,
            (gov_names,),
        )
        for r in cur.fetchall():
            stats[r["governorate"]]["events_count"] = int(r["cnt"])

        # 2. Issues per governorate
        cur.execute(
            """
            SELECT ai.governorate_name, COUNT(*) AS cnt
            FROM article_issues ai
            JOIN eligible_gold_articles aa ON aa.id = ai.article_id
            WHERE ai.governorate_name = ANY(%s)
            GROUP BY ai.governorate_name;
            """,
            (gov_names,),
        )
        for r in cur.fetchall():
            stats[r["governorate_name"]]["issues_count"] = int(r["cnt"])

        # 3. Articles mentioning each governorate (via event_locations, article_issues, or entities)
        cur.execute(
            """
            WITH gov_mentions AS (
                SELECT el.governorate AS gov, ae.article_id
                FROM event_locations el
                JOIN article_events ae ON ae.id = el.event_id
                JOIN eligible_gold_articles aa ON aa.id = ae.article_id
                WHERE el.governorate = ANY(%s)
                UNION
                SELECT ai.governorate_name AS gov, ai.article_id
                FROM article_issues ai
                JOIN eligible_gold_articles aa ON aa.id = ai.article_id
                WHERE ai.governorate_name = ANY(%s)
                UNION
                SELECT ent.entity_name AS gov, ent.article_id
                FROM article_entities ent
                JOIN eligible_gold_articles aa ON aa.id = ent.article_id
                WHERE ent.entity_name = ANY(%s)
            )
            SELECT gov, COUNT(DISTINCT article_id) AS cnt
            FROM gov_mentions
            GROUP BY gov;
            """,
            (gov_names, gov_names, gov_names),
        )
        for r in cur.fetchall():
            stats[r["gov"]]["articles_count"] = int(r["cnt"])

    items = sorted(stats.values(), key=lambda x: (x["articles_count"], x["events_count"]), reverse=True)
    return {"governorates": items}


@app.get("/api/governorates/{gov_name}")
def get_governorate_details(gov_name: str, limit: int = Query(default=1000, ge=1, le=5000)) -> dict[str, Any]:
    """Return live articles, events, and issues for a specific Egyptian governorate."""
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            WITH matched_articles AS (
                SELECT DISTINCT ae.article_id
                FROM event_locations el
                JOIN article_events ae ON ae.id = el.event_id
                JOIN eligible_gold_articles aax ON aax.id = ae.article_id
                WHERE el.governorate = %s
                UNION
                SELECT DISTINCT ai.article_id
                FROM article_issues ai
                JOIN eligible_gold_articles aax ON aax.id = ai.article_id
                WHERE ai.governorate_name = %s
                UNION
                SELECT DISTINCT ent.article_id
                FROM article_entities ent
                JOIN eligible_gold_articles aax ON aax.id = ent.article_id
                WHERE ent.entity_name = %s
            )
            SELECT
                aa.id,
                aa.canonical_url,
                aa.source_name,
                aa.title,
                aa.published_at,
                aa.category,
                aa.tone,
                aa.summary_generated,
                cia.impact_label,
                cia.impact_level,
                cia.impact_scope,
                cia.confidence_score
            FROM eligible_gold_articles aa
            JOIN matched_articles ma ON ma.article_id = aa.id
            LEFT JOIN country_impact_assessments cia
                ON cia.article_id = aa.id AND cia.country_code = 'EG'
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (gov_name, gov_name, gov_name, limit),
        )
        articles = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT
                ae.id,
                ae.event_title,
                ae.event_description,
                ae.event_type,
                ae.action,
                ae.event_status,
                ae.event_date,
                ae.expected_outcome,
                el.city,
                aa.source_name,
                aa.canonical_url,
                aa.published_at
            FROM article_events ae
            JOIN event_locations el ON el.event_id = ae.id
            JOIN eligible_gold_articles aa ON aa.id = ae.article_id
            WHERE el.governorate = %s
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (gov_name, limit),
        )
        events = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT
                ai.id,
                ai.sector,
                ai.issue_type,
                ai.issue_description,
                ai.severity,
                ai.evidence,
                aa.title,
                aa.source_name,
                aa.canonical_url,
                aa.published_at
            FROM article_issues ai
            JOIN eligible_gold_articles aa ON aa.id = ai.article_id
            WHERE ai.governorate_name = %s
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (gov_name, limit),
        )
        issues = [dict(r) for r in cur.fetchall()]

    coords = GOVERNORATES_COORDS.get(gov_name)
    return {
        "governorate": gov_name,
        "coords": {"lat": coords[0], "lon": coords[1]} if coords else None,
        "articles": articles,
        "events": events,
        "issues": issues,
    }


@app.get("/api/clusters")
def get_story_clusters(limit: int = Query(default=200, ge=1, le=2000)) -> dict[str, Any]:
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                cluster_id,
                main_title,
                category,
                summary,
                egypt_impact_label,
                confidence_score,
                latest_published_at,
                sources_count,
                unique_media_count
            FROM story_clusters sc
            WHERE unique_media_count > 1
              AND EXISTS (
                  SELECT 1 FROM story_cluster_articles sca
                  JOIN eligible_gold_articles aa ON aa.canonical_url = sca.canonical_url
                  WHERE sca.cluster_id = sc.cluster_id
              )
              AND NOT EXISTS (
                  SELECT 1 FROM story_cluster_articles sca
                  LEFT JOIN eligible_gold_articles aa ON aa.canonical_url = sca.canonical_url
                  WHERE sca.cluster_id = sc.cluster_id AND aa.id IS NULL
              )
            ORDER BY unique_media_count DESC, latest_published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (limit,),
        )
        clusters = [dict(r) for r in cur.fetchall()]
        for cl in clusters:
            cur.execute(
                """
                SELECT
                    sca.source_name,
                    sca.title,
                    sca.canonical_url,
                    sca.tone,
                    sca.published_at,
                    sca.egypt_label,
                    aa.summary_generated,
                    ae.event_date,
                    ae.event_status
                FROM story_cluster_articles sca
                JOIN eligible_gold_articles aa
                    ON aa.canonical_url = sca.canonical_url
                LEFT JOIN article_events ae
                    ON ae.article_id = aa.id
                WHERE sca.cluster_id = %s
                ORDER BY sca.published_at DESC NULLS LAST;
                """,
                (cl["cluster_id"],),
            )
            cl["sources"] = [dict(s) for s in cur.fetchall()]
    return {"clusters": clusters}


@app.get("/api/data-quality")
def get_data_quality_metrics() -> dict[str, Any]:
    """Return empirical data completeness, scraping health, and analysis failure rates per source."""
    import json

    summary_path = PROJECT_ROOT / "data" / "latest_run_summary.json"
    run_summary = {}
    if summary_path.exists():
        try:
            run_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            run_summary = {}
    source_health_map = run_summary.get("source_health") or {}

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                aa.source_name,
                COUNT(*) AS analyzed_total,
                COUNT(aa.published_at) AS with_published_date,
                COUNT(*) FILTER (WHERE length(trim(aa.summary_generated)) >= 60) AS with_sufficient_summary,
                COUNT(ae.event_date) AS with_explicit_event_date,
                (
                    SELECT COUNT(*)
                    FROM llm_failures lf
                    WHERE lf.source_name = aa.source_name
                ) AS llm_failures_count
            FROM eligible_gold_articles aa
            LEFT JOIN article_events ae ON ae.article_id = aa.id
            GROUP BY aa.source_name
            ORDER BY analyzed_total DESC;
            """
        )
        db_sources = [dict(r) for r in cur.fetchall()]

        cur.execute(
            """
            SELECT
                COUNT(*) AS total_articles,
                COUNT(published_at) AS total_with_date,
                COUNT(*) FILTER (WHERE length(trim(summary_generated)) >= 60) AS total_with_summary,
                (SELECT COUNT(*) FROM llm_failures) AS total_llm_failures,
                (SELECT COUNT(*) FROM article_chunks WHERE embedding IS NOT NULL) AS embedded_chunks,
                (SELECT COUNT(*) FROM article_chunks) AS total_chunks
            FROM eligible_gold_articles;
            """
        )
        overall = dict(cur.fetchone() or {})

    per_source = []
    for row in db_sources:
        sname = row["source_name"]
        sh = source_health_map.get(sname) or {}
        total = max(1, int(row["analyzed_total"]))
        failures = int(row["llm_failures_count"] or 0)
        per_source.append(
            {
                "source_name": sname,
                "analyzed_total": int(row["analyzed_total"]),
                "date_completeness_pct": round(100.0 * int(row["with_published_date"]) / total, 1),
                "summary_completeness_pct": round(100.0 * int(row["with_sufficient_summary"]) / total, 1),
                "explicit_event_date_count": int(row["with_explicit_event_date"]),
                "llm_failures_count": failures,
                "llm_failure_rate_pct": round(100.0 * failures / (total + failures), 2),
                "avg_word_count": sh.get("avg_word_count", 0),
                "dropped_short_in_last_run": sh.get("dropped_short_in_run", 0),
                "extraction_status": sh.get("extraction_status", "healthy"),
            }
        )

    tot_art = max(1, int(overall.get("total_articles", 1)))
    tot_fail = int(overall.get("total_llm_failures", 0))
    return {
        "last_scrape_cairo": run_summary.get("cairo_timestamp"),
        "overall": {
            "total_articles": int(overall.get("total_articles", 0)),
            "date_completeness_pct": round(100.0 * int(overall.get("total_with_date", 0)) / tot_art, 1),
            "summary_completeness_pct": round(100.0 * int(overall.get("total_with_summary", 0)) / tot_art, 1),
            "llm_failures_total": tot_fail,
            "llm_success_rate_pct": round(100.0 * tot_art / (tot_art + tot_fail), 2),
            "rag_embedding_coverage_pct": round(
                100.0 * int(overall.get("embedded_chunks", 0)) / max(1, int(overall.get("total_chunks", 1))),
                1,
            ),
        },
        "sources": per_source,
    }


@app.get("/api/issues")
def get_all_issues(
    severity: str | None = Query(default=None),
    sector: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if severity:
        clauses.append("ai.severity = %s")
        params.append(severity)
    if sector:
        clauses.append("ai.sector = %s")
        params.append(sector)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                ai.id,
                ai.sector,
                ai.issue_type,
                ai.issue_description,
                ai.governorate_name,
                ai.severity,
                ai.evidence,
                aa.title,
                aa.source_name,
                aa.canonical_url,
                aa.published_at
            FROM article_issues ai
            JOIN eligible_gold_articles aa ON aa.id = ai.article_id
            {where_sql}
            ORDER BY
                CASE ai.severity
                    WHEN 'حرج' THEN 1
                    WHEN 'مرتفع' THEN 2
                    WHEN 'متوسط' THEN 3
                    ELSE 4
                END,
                aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"count": len(rows), "issues": rows}


@app.get("/api/events")
def get_all_events(
    status: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("ae.event_status = %s")
        params.append(status)
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                ae.id,
                ae.event_title,
                ae.event_description,
                ae.event_type,
                ae.action,
                ae.event_status,
                ae.event_date,
                ae.expected_outcome,
                aa.source_name,
                aa.canonical_url,
                aa.published_at,
                (
                    SELECT string_agg(DISTINCT COALESCE(el.governorate, el.city), '، ')
                    FROM event_locations el
                    WHERE el.event_id = ae.id
                ) AS locations_label
            FROM article_events ae
            JOIN eligible_gold_articles aa ON aa.id = ae.article_id
            {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"count": len(rows), "events": rows}


@app.get("/api/events/{event_id}")
def get_event_timeline(event_id: int) -> dict[str, Any]:
    """Return one event and the publication timeline of its story cluster."""
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT ae.id, ae.article_id, ae.event_title, ae.event_description,
                   ae.event_type, ae.action, ae.event_status, ae.event_date,
                   ae.expected_outcome, aa.title AS article_title,
                   aa.source_name, aa.canonical_url, aa.published_at,
                   COALESCE((SELECT string_agg(DISTINCT COALESCE(el.governorate, el.city), '، ')
                             FROM event_locations el WHERE el.event_id = ae.id), '') AS locations_label
            FROM article_events ae
            JOIN eligible_gold_articles aa ON aa.id = ae.article_id
            WHERE ae.id = %s;
            """,
            (event_id,),
        )
        event = cur.fetchone()
        if not event:
            return {"event": None, "timeline": []}
        event = dict(event)
        cur.execute(
            """
            SELECT cluster_id FROM story_cluster_articles
            WHERE article_id = %s ORDER BY cluster_id LIMIT 1;
            """,
            (event["article_id"],),
        )
        cluster = cur.fetchone()
        if cluster:
            cur.execute(
                """
                SELECT sca.article_id, sca.source_name, sca.title, sca.canonical_url,
                       sca.published_at, sca.tone, aa.summary_generated,
                       ae.event_date, ae.event_title
                FROM story_cluster_articles sca
                LEFT JOIN analyzed_articles aa ON aa.id = sca.article_id
                LEFT JOIN article_events ae ON ae.article_id = sca.article_id
                WHERE sca.cluster_id = %s
                ORDER BY sca.published_at ASC NULLS LAST;
                """,
                (cluster["cluster_id"],),
            )
            timeline = [dict(row) for row in cur.fetchall()]
        else:
            timeline = [
                {
                    "article_id": event["article_id"],
                    "source_name": event["source_name"],
                    "title": event["article_title"],
                    "canonical_url": event["canonical_url"],
                    "published_at": event["published_at"],
                    "event_date": event["event_date"],
                    "event_title": event["event_title"],
                }
            ]
    return {"event": event, "timeline": timeline}


@app.get("/api/personalized-feed")
def get_personalized_feed(
    governorate: str | None = Query(default=None, max_length=80),
    category: str | None = Query(default=None, max_length=80),
    days: int = Query(default=1, ge=1, le=30),
    limit: int = Query(default=40, ge=1, le=100),
) -> dict[str, Any]:
    """A lightweight personalized feed; preferences stay in the browser."""
    clauses = ["aa.published_at >= NOW() - (%s * INTERVAL '1 day')"]
    params: list[Any] = [days]
    if category:
        clauses.append("aa.category = %s")
        params.append(category)
    if governorate:
        clauses.append("""(
            EXISTS (SELECT 1 FROM article_events ev JOIN event_locations el ON el.event_id = ev.id
                    WHERE ev.article_id = aa.id AND (el.governorate = %s OR el.city = %s))
            OR EXISTS (SELECT 1 FROM article_issues ai WHERE ai.article_id = aa.id AND ai.governorate_name = %s)
            OR EXISTS (SELECT 1 FROM article_entities ent WHERE ent.article_id = aa.id AND ent.entity_name = %s)
        )""")
        params.extend([governorate] * 4)
    params.append(limit)
    where_sql = " AND ".join(clauses)
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT aa.id, aa.title, aa.source_name, aa.category, aa.summary_generated,
                   aa.canonical_url, aa.published_at,
                   COALESCE((SELECT MAX(sc.unique_media_count)
                             FROM story_cluster_articles sca
                             JOIN story_clusters sc ON sc.cluster_id = sca.cluster_id
                             WHERE sca.article_id = aa.id), 1) AS source_coverage,
                   (ae.event_date IS NOT NULL) AS has_explicit_event_date,
                   ae.event_date,
                   CASE WHEN COALESCE((SELECT MAX(sc.unique_media_count)
                                      FROM story_cluster_articles sca
                                      JOIN story_clusters sc ON sc.cluster_id = sca.cluster_id
                                      WHERE sca.article_id = aa.id), 1) > 1
                        THEN 'تغطية متعددة المصادر' ELSE 'مصدر واحد في الأرشيف' END AS coverage_label
            FROM eligible_rag_articles aa
            LEFT JOIN article_events ae ON ae.article_id = aa.id
            WHERE {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST, aa.id DESC
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(row) for row in cur.fetchall()]
    return {
        "count": len(rows),
        "articles": rows,
        "filters": {"governorate": governorate, "category": category, "days": days},
    }


@app.get("/api/entities/top")
def get_top_entities(
    entity_type: str | None = Query(default=None),
    limit: int = Query(default=18, ge=1, le=60),
) -> dict[str, Any]:
    clauses = ["length(entity_name) >= 2"]
    params: list[Any] = []
    if entity_type:
        clauses.append("entity_type = %s")
        params.append(entity_type)
    where_sql = f"WHERE {' AND '.join(clauses)}"
    params.append(limit)

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT
                entity_name,
                entity_type,
                COUNT(DISTINCT article_id) AS mentions_count
            FROM article_entities ae
            JOIN eligible_gold_articles aa ON aa.id = ae.article_id
            {where_sql}
            GROUP BY entity_name, entity_type
            ORDER BY mentions_count DESC
            LIMIT %s;
            """,
            params,
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"entities": rows}


@app.get("/api/entities/{entity_name}/articles")
def get_entity_articles(
    entity_name: str,
    limit: int = Query(default=300, ge=1, le=2000),
) -> dict[str, Any]:
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT DISTINCT
                aa.id,
                aa.title,
                aa.source_name,
                aa.category,
                aa.summary_generated,
                aa.canonical_url,
                aa.published_at,
                cia.impact_label
            FROM article_entities ae
            JOIN eligible_gold_articles aa ON aa.id = ae.article_id
            LEFT JOIN country_impact_assessments cia
                ON cia.article_id = aa.id AND cia.country_code = 'EG'
            WHERE ae.entity_name = %s
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s;
            """,
            (entity_name, limit),
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"entity_name": entity_name, "articles": rows}


@app.get("/api/articles")
def get_all_articles(
    q: str | None = Query(default=None),
    category: str | None = Query(default=None),
    source: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    clauses: list[str] = []
    params: list[Any] = []
    if q and q.strip():
        like_pat = f"%{q.strip()}%"
        clauses.append("(aa.title ILIKE %s OR aa.summary_generated ILIKE %s)")
        params.extend([like_pat, like_pat])
    if category and category.strip():
        clauses.append("aa.category = %s")
        params.append(category.strip())
    if source and source.strip():
        clauses.append("aa.source_name = %s")
        params.append(source.strip())
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"SELECT COUNT(*) AS total FROM eligible_gold_articles aa {where_sql};",
            params,
        )
        total = int((cur.fetchone() or {}).get("total", 0))

        cur.execute(
            f"""
            SELECT
                aa.id,
                aa.canonical_url,
                aa.source_name,
                aa.title,
                aa.published_at,
                aa.category,
                aa.tone,
                aa.summary_generated,
                cia.impact_label,
                cia.impact_level,
                cia.impact_scope,
                cia.confidence_score
            FROM eligible_gold_articles aa
            LEFT JOIN country_impact_assessments cia
                ON cia.article_id = aa.id AND cia.country_code = 'EG'
            {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST
            LIMIT %s OFFSET %s;
            """,
            params + [limit, offset],
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"total": total, "count": len(rows), "articles": rows}


# --- Telegram (public channels) -------------------------------------------------


@app.get("/api/telegram")
def get_telegram_news(
    q: str | None = Query(default=None),
    limit: int = Query(default=60, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """Return Telegram posts ingested from public channels, newest first."""
    clauses = ["sd.source_type = 'telegram'"]
    params: list[Any] = []
    if q and q.strip():
        like_pat = f"%{q.strip()}%"
        clauses.append("(aa.title ILIKE %s OR aa.summary_generated ILIKE %s)")
        params.extend([like_pat, like_pat])
    where_sql = f"WHERE {' AND '.join(clauses)}"

    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            f"""
            SELECT COUNT(*) AS total
            FROM analyzed_articles aa
            JOIN source_documents sd ON sd.id = aa.source_document_id
            {where_sql};
            """,
            params,
        )
        total = int((cur.fetchone() or {}).get("total", 0))

        cur.execute(
            f"""
            SELECT
                aa.id,
                aa.canonical_url,
                aa.source_name,
                aa.title,
                aa.published_at,
                aa.category,
                aa.tone,
                aa.summary_generated,
                sd.source_item_id AS telegram_post_id
            FROM analyzed_articles aa
            JOIN source_documents sd ON sd.id = aa.source_document_id
            {where_sql}
            ORDER BY aa.published_at DESC NULLS LAST, aa.id DESC
            LIMIT %s OFFSET %s;
            """,
            params + [limit, offset],
        )
        rows = [dict(r) for r in cur.fetchall()]
    return {"total": total, "count": len(rows), "posts": rows}


@app.get("/api/telegram/sources")
def get_telegram_sources() -> dict[str, Any]:
    """Return configured Telegram channels plus their ingested post counts."""
    from src.telegram_collector import load_telegram_sources_config

    config = load_telegram_sources_config()
    with _get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT cs.display_name AS source_name, COUNT(*) AS count
            FROM analyzed_articles aa
            JOIN source_documents sd ON sd.id = aa.source_document_id
            JOIN content_sources cs ON cs.id = sd.content_source_id
            WHERE sd.source_type = 'telegram'
            GROUP BY cs.display_name;
            """
        )
        counts = {str(r["source_name"]): int(r["count"]) for r in cur.fetchall()}

    channels = []
    for channel in config.get("telegram_channels") or []:
        name = channel.get("source_name") or ""
        channels.append(
            {
                "source_name": name,
                "handle": channel.get("handle") or "",
                "egypt_focus": bool(channel.get("egypt_focus")),
                "ingested_count": counts.get(name, 0),
            }
        )
    return {"count": len(channels), "channels": channels}


@app.post("/api/admin/ingest-telegram")
def ingest_telegram_now(
    request: Request,
    limit_per_source: int = Query(default=2, ge=1, le=25),
    use_llm_analysis: bool = Query(default=True),
    sync_rag: bool = Query(default=True),
) -> dict[str, Any]:
    """Run one bounded Telegram collection pass on demand."""
    _verify_admin_token_if_configured(request)
    from src.telegram_collector import run_telegram_news_pipeline

    return run_telegram_news_pipeline(
        limit_per_source=limit_per_source,
        use_llm_analysis=use_llm_analysis,
        sync_rag=sync_rag,
    )


from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from src.rag_engine import (
    answer_question_with_rag,
    answer_question_with_rag_stream,
    sync_rag_chunks_and_embeddings,
)


class RagAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: uuid.UUID
    request_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    governorate: str | None = Field(default=None, max_length=80)
    category: str | None = Field(default=None, max_length=80)
    days: int | None = Field(default=None, ge=1, le=3650)
    date_preset: Literal[
        "all",
        "today",
        "last_24h",
        "last_7d",
        "last_30d",
        "yesterday",
        "this_week",
        "last_week",
        "this_month",
        "last_month",
        "specific",
        "custom",
    ] | None = None
    date_from: str | None = Field(default=None, max_length=10)
    date_to: str | None = Field(default=None, max_length=10)
    top_k: int = Field(default=5, ge=1, le=10)
    history: list[dict[str, str]] | None = Field(default=None, max_length=40)
    source_types: list[Literal["newspaper", "youtube"]] | None = None


def _resolve_request_date_window(req: RagAskRequest):
    """Validate and resolve one Cairo-local date window for retrieval and discovery."""
    from src.date_window import DateWindowError, parse_date_window

    try:
        return parse_date_window(
            req.question,
            preset=req.date_preset,
            date_from=req.date_from,
            date_to=req.date_to,
        )
    except DateWindowError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_date_range", "message": str(exc)},
        ) from exc


def _conversation_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ConversationNotFound):
        return HTTPException(status_code=404, detail={"code": "conversation_not_found", "message": "ابدأ محادثة جديدة للمتابعة."})
    if isinstance(exc, ConversationLimitReached):
        return HTTPException(status_code=429, detail={
            "code": "question_limit_reached",
            "message": "استخدمت الأسئلة الأربعة في هذه المحادثة. ابدأ محادثة جديدة للمتابعة.",
            **conversation_state(exc.conversation_id, exc.question_count),
        })
    if isinstance(exc, IdempotencyConflict):
        return HTTPException(status_code=409, detail={"code": "request_id_reused", "message": "معرّف الطلب مستخدم لسؤال مختلف."})
    raise exc


def _request_fingerprint(req: RagAskRequest) -> str:
    values = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    values.pop("request_id", None)
    canonical = json.dumps(values, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@app.post("/api/rag/conversations", status_code=201)
def rag_create_conversation() -> dict[str, Any]:
    return create_conversation(_get_conn)


@app.get("/api/rag/conversations/{conversation_id}")
def rag_get_conversation(conversation_id: uuid.UUID) -> dict[str, Any]:
    state = get_conversation(_get_conn, conversation_id)
    if state is None:
        raise _conversation_error(ConversationNotFound())
    return state


class DiscoveryDecisionRequest(BaseModel):
    token: str = Field(..., min_length=10, max_length=200)


@app.post("/api/rag/discovery/approve")
def rag_discovery_approve(req: DiscoveryDecisionRequest) -> dict[str, Any]:
    """Record explicit user consent and start bounded discovery.

    No YouTube search or transcript acquisition happens before this endpoint
    atomically moves the persisted approval from pending to approved.
    """
    from src.youtube_consent import (
        APPROVED,
        COMPLETED,
        DECLINED,
        EXPIRED,
        FAILED,
        PENDING,
        PROCESSING,
        start_approval,
    )

    approval = start_approval(req.token)
    if approval is None:
        raise HTTPException(status_code=404, detail={"code": "approval_not_found", "message": "طلب الموافقة غير موجود."})
    status = str(approval.get("status") or "")
    # Idempotent: a repeat approval (double click, retry, or poll race)
    # returns the one authoritative persisted operation state.  It never
    # starts a second job and never changes a terminal result.
    if status in {APPROVED, PROCESSING, COMPLETED, FAILED}:
        return {"ok": True, "approval": approval}
    if status == PENDING:
        raise HTTPException(status_code=409, detail={"code": "approval_not_started", "message": "تعذر بدء البحث."})
    if status == DECLINED:
        raise HTTPException(status_code=409, detail={"code": "approval_cancelled", "message": "تم إلغاء طلب الموافقة ولا يمكن بدء البحث بعده."})
    if status == EXPIRED:
        raise HTTPException(status_code=410, detail={"code": "approval_expired", "message": "انتهت صلاحية طلب الموافقة. أعد السؤال."})
    raise HTTPException(status_code=409, detail={"code": "approval_not_pending", "message": "تمت معالجة طلب الموافقة بالفعل."})


@app.post("/api/rag/discovery/decline")
def rag_discovery_decline(req: DiscoveryDecisionRequest) -> dict[str, Any]:
    """Record a refusal. This endpoint never starts discovery."""
    from src.youtube_consent import DECLINED, PENDING, decline

    approval = decline(req.token)
    if approval is None:
        raise HTTPException(status_code=404, detail={"code": "approval_not_found", "message": "طلب الموافقة غير موجود."})
    status = str(approval.get("status") or "")
    if status in {DECLINED, PENDING}:
        return {"ok": True, "approval": approval}
    raise HTTPException(status_code=409, detail={"code": "approval_already_decided", "message": "لا يمكن التراجع بعد بدء البحث."})


@app.get("/api/rag/discovery/status")
def rag_discovery_status(token: str = Query(..., min_length=10, max_length=200)) -> dict[str, Any]:
    from src.youtube_consent import approval_status

    approval = approval_status(token)
    if approval is None:
        raise HTTPException(status_code=404, detail={"code": "approval_not_found", "message": "طلب الموافقة غير موجود."})
    return {"ok": True, "approval": approval}




@app.get("/api/youtube/metadata-search")
def youtube_metadata_search(
    q: str = Query(..., min_length=2, max_length=300),
    limit: int = Query(5, ge=1, le=10),
) -> dict[str, Any]:
    """Search cached YouTube metadata only. No transcript retrieval."""
    videos = search_cached_youtube_metadata(q, limit=limit)
    return {
        "videos": videos,
        "result_type": "metadata_only",
        "notice": "\u0645\u0637\u0627\u0628\u0642\u0629 \u0627\u0644\u0639\u0646\u0627\u0648\u064a\u0646 \u0648\u0627\u0644\u0628\u064a\u0627\u0646\u0627\u062a \u0641\u0642\u0637.",
    }

@app.get("/api/youtube/registry")
def youtube_registry(
    verified_only: bool = Query(False),
    classification: str | None = Query(None, max_length=80),
    limit: int = Query(100, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    """Read-only registry summary, ranking, and evidence-gap view."""
    with _get_conn() as conn:
        summary = youtube_channel_summary(conn)
        gaps = youtube_gap_report(conn)
        channels = list_youtube_channels(
            conn,
            verified_only=verified_only,
            classification=classification,
            limit=limit,
            offset=offset,
        )
    return {"summary": summary, "gaps": gaps, **channels}


@app.get("/api/youtube/registry/channels")
def youtube_registry_channels(
    verified_only: bool = Query(False),
    classification: str | None = Query(None, max_length=80),
    limit: int = Query(100, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    with _get_conn() as conn:
        return list_youtube_channels(
            conn,
            verified_only=verified_only,
            classification=classification,
            limit=limit,
            offset=offset,
        )


@app.get("/api/youtube/registry/channels/{candidate_key}")
def youtube_registry_channel(candidate_key: str) -> dict[str, Any]:
    with _get_conn() as conn:
        channel = get_youtube_channel(conn, candidate_key)
    if channel is None:
        raise HTTPException(status_code=404, detail="لم يتم العثور على القناة في سجل يوتيوب.")
    return channel


@app.get("/api/youtube/registry/gaps")
def youtube_registry_gaps() -> dict[str, Any]:
    with _get_conn() as conn:
        return youtube_gap_report(conn)


@app.get("/api/youtube/registry/policies")
def youtube_registry_policies(active_only: bool = Query(False)) -> dict[str, Any]:
    with _get_conn() as conn:
        return {"policies": list_youtube_policies(conn, active_only=active_only)}


@app.get("/api/youtube/overview")
def youtube_overview_route() -> dict[str, Any]:
    """Read-only funnel and recent operations for the YouTube page."""
    with _get_conn() as conn:
        return build_youtube_overview(conn)


@app.get("/api/youtube/acquisition")
def youtube_acquisition(
    status: str | None = Query(None, max_length=80),
    limit: int = Query(20, ge=1, le=200),
) -> dict[str, Any]:
    """Read-only acquisition state for cached metadata and stored video rows."""
    with _get_conn() as conn:
        return _public_payload(list_youtube_discovery(conn, limit=limit, status=status))


@app.get("/api/youtube/acquisition/summary")
def youtube_acquisition_summary_route() -> dict[str, Any]:
    with _get_conn() as conn:
        return youtube_acquisition_summary(conn)


@app.get("/api/youtube/pilot-status")
def youtube_pilot_status_route() -> dict[str, Any]:
    """Read-only Phase 3 pilot status; never writes or indexes."""
    try:
        with _get_conn() as conn:
            return build_pilot_status(conn)
    except Exception:
        # The local transcript and validation remain visible even if the DB is down.
        return build_pilot_status(None)


@app.get("/api/youtube/acquisition/{video_id}")
def youtube_acquisition_detail(video_id: str) -> dict[str, Any]:
    with _get_conn() as conn:
        detail = get_youtube_acquisition(conn, video_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="لم يتم العثور على سجل استحواذ لهذا الفيديو.")
    return _public_payload(detail)


@app.post("/api/youtube/acquisition/{video_id}/acquire")
def youtube_public_acquire(
    video_id: str,
    request: Request,
    allow_cohere: bool = Query(False),
    persist: bool = Query(True),
    max_retries: int = Query(2, ge=0, le=5),
    embed: bool = Query(True),
) -> dict[str, Any]:
    """Run the public transcript priority chain for one video.

    Publisher page -> YouTube captions -> visible transcript UI -> public
    audio + Cohere (only when explicitly enabled and permitted). A provider
    failure is reported in ``attempts`` and does not abort the remaining routes.
    """
    _verify_admin_token_if_configured(request)

    def _disabled_embedder(texts: list[str]) -> list[None]:
        return [None] * len(texts)

    try:
        return _public_payload(
            run_public_acquisition(
                video_id,
                allow_cohere=allow_cohere,
                persist=persist,
                max_retries=max_retries,
                keep_audio=False,
                embedder=None if embed else _disabled_embedder,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="تعذر بدء الاستحواذ: معرّف الفيديو غير صالح.") from exc
    except Exception as exc:
        logger.exception("Public acquisition failed for video_id=%s", video_id)
        raise HTTPException(
            status_code=502,
            detail="تعذر إكمال الاستحواذ العام. راجع سجلات الخادم.",
        ) from exc


@app.get("/api/youtube/acquisition/{video_id}/status")
def youtube_public_acquisition_status(video_id: str) -> dict[str, Any]:
    from src.cohere_audio_transcription import CohereConfig

    status = get_public_acquisition_status(video_id)
    if status is None:
        raise HTTPException(status_code=404, detail="لم يتم العثور على حالة استحواذ لهذا الفيديو.")
    config = CohereConfig.from_env()
    status["cohere"] = {
        "enabled": config.enabled,
        "configured": bool(config.api_key),
        "model": config.model,
        "language": config.language,
        "endpoint": config.endpoint,
    }
    return _public_payload(status)


@app.get("/api/youtube/acquisition/{video_id}/transcript")
def youtube_public_transcript(video_id: str) -> dict[str, Any]:
    inspection = get_public_transcript_inspection(video_id)
    if inspection is None:
        raise HTTPException(status_code=404, detail="لم يتم العثور على نص مخزن لهذا الفيديو.")
    return _public_payload(inspection)


@app.post("/api/rag/ask")
def rag_ask(req: RagAskRequest) -> dict[str, Any]:
    date_window = _resolve_request_date_window(req)
    try:
        started = start_question(_get_conn, req.conversation_id, req.request_id, _request_fingerprint(req))
    except (ConversationNotFound, ConversationLimitReached, IdempotencyConflict) as exc:
        raise _conversation_error(exc) from exc
    if started.cached_response is not None:
        return started.cached_response
    lease = started.lease
    assert lease is not None
    try:
        response = answer_question_with_rag(
            question=req.question,
            governorate=req.governorate or None,
            category=req.category or None,
            days=req.days if (req.days and req.days > 0) else None,
            top_k=max(1, min(10, req.top_k)),
            history=req.history or None,
            source_types=tuple(req.source_types) if req.source_types else None,
            trace_id=str(req.request_id),
            conversation_id=str(req.conversation_id),
            request_id=str(req.request_id),
            date_window=date_window,
        )
        return complete_question(lease, response)
    except Exception:
        if not getattr(lease.connection, "closed", False):
            abort_question(lease)
        raise


@app.post("/api/rag/ask/stream")
def rag_ask_stream(req: RagAskRequest) -> StreamingResponse:
    """Stream real-time tokens and sources via Server-Sent Events (SSE)."""
    date_window = _resolve_request_date_window(req)
    try:
        started = start_question(_get_conn, req.conversation_id, req.request_id, _request_fingerprint(req))
    except (ConversationNotFound, ConversationLimitReached, IdempotencyConflict) as exc:
        raise _conversation_error(exc) from exc

    if started.cached_response is not None:
        result = started.cached_response

        def replay_cached():
            answer = result.get("answer", "")
            if answer:
                yield f"data: {json.dumps({'type': 'token', 'content': answer}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'final', **result}, ensure_ascii=False)}\n\n"
            yield 'data: {"type":"done"}\n\n'

        stream = replay_cached()
    else:
        lease = started.lease
        assert lease is not None

        def counted_stream():
            completed = False
            try:
                source = answer_question_with_rag_stream(
                    question=req.question,
                    governorate=req.governorate or None,
                    category=req.category or None,
                    days=req.days if (req.days and req.days > 0) else None,
                    top_k=max(1, min(10, req.top_k)),
                    history=req.history or None,
                    source_types=tuple(req.source_types) if req.source_types else None,
                    trace_id=str(req.request_id),
                    conversation_id=str(req.conversation_id),
                    request_id=str(req.request_id),
                    date_window=date_window,
                )
                for event in source:
                    if event.startswith("data: "):
                        try:
                            payload = json.loads(event[6:].strip())
                        except (ValueError, TypeError):
                            yield event
                            continue
                        if payload.get("type") == "final":
                            saved = complete_question(lease, payload)
                            completed = True
                            yield f"data: {json.dumps({'type': 'final', **saved}, ensure_ascii=False)}\n\n"
                            continue
                    yield event
            finally:
                if not completed:
                    if not getattr(lease.connection, "closed", False):
                        abort_question(lease)

        stream = counted_stream()

    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/rag/sync")
def rag_sync(request: Request) -> dict[str, Any]:
    _verify_admin_token_if_configured(request)
    return sync_rag_chunks_and_embeddings()


