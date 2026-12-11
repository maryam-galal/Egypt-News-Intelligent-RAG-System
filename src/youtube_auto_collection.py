"""Scheduled keyword-driven YouTube discovery, acquisition and indexing.

The pipeline is deliberately independent from the chatbot request path. It
loads persisted keywords, searches the YouTube Data API in bounded windows,
registers candidates, reuses indexed transcripts, acquires captions/audio when
needed, validates chunks/embeddings, and records checkpoints and run history.

Every public function is idempotent enough to be retried by Airflow: candidates
are unique by video_id, transcript persistence is upsert-based, and a run row is
keyed by the Airflow run id.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Sequence

import psycopg2
from psycopg2.extras import Json, RealDictCursor

from src.db_loader import get_db_config
from src.public_transcript_pipeline import (
    get_video_knowledge_states,
    run_public_acquisition,
)
from src.youtube_auto_config import AutoCollectionConfig
from src.youtube_api_metadata import (
    YouTubeApiError,
    YouTubeConfigurationError,
    YouTubeDataAPIClient,
)
from src.youtube_keywords import (
    compute_window,
    ensure_auto_schema,
    extract_keywords_from_articles,
    load_checkpoint,
    normalize_keyword,
    record_checkpoint_failure,
    record_checkpoint_success,
    seed_predefined_keywords,
    select_keywords_for_run,
)
from src.youtube_source_discovery import search_videos_for_source_leads
from src.youtube_public_transcript import YouTubeAudioDownloader

logger = logging.getLogger("egypt_news.youtube_auto_collection")

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _connect(db_config: Mapping[str, Any] | None = None):
    conn = psycopg2.connect(
        **dict(db_config or get_db_config()), cursor_factory=RealDictCursor, connect_timeout=10
    )
    conn.set_client_encoding("UTF8")
    return conn


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _rfc3339(value: Any) -> str | None:
    """Format a database timestamp as the RFC 3339 value YouTube expects."""
    if value is None or value == "":
        return None
    parsed: datetime | None = None
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return str(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _candidate_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "video_id": str(row.get("video_id") or ""),
        "title": str(row.get("title") or ""),
        "description": str(row.get("description") or ""),
        "channel_id": str(row.get("channel_id") or ""),
        "channel_title": str(row.get("channel_title") or ""),
        "published_at": _iso(row.get("published_at")) or "",
        "url": str(row.get("video_url") or f"https://www.youtube.com/watch?v={row.get('video_id') or ''}"),
        "query": str(row.get("query") or ""),
        "keyword": str(row.get("keyword") or ""),
        "matched_keywords": _jsonable(row.get("matched_keywords") or []),
        "relevance_score": float(row.get("relevance_score") or 0.0),
        "discovery_source": str(row.get("discovery_source") or "youtube_data_api"),
        "status": str(row.get("status") or "registered"),
        "status_reason": str(row.get("status_reason") or ""),
        "duration_seconds": row.get("duration_seconds"),
    }


def _relevance_score(keyword: str, title: str, description: str) -> float:
    keyword_norm = normalize_keyword(keyword)
    text_norm = normalize_keyword(f"{title or ''} {description or ''}")
    if not keyword_norm or not text_norm:
        return 0.0
    keyword_parts = {part for part in keyword_norm.split(" ") if len(part) >= 2}
    text_parts = {part for part in text_norm.split(" ") if len(part) >= 2}
    if not keyword_parts:
        return 0.0
    coverage = len(keyword_parts & text_parts) / len(keyword_parts)
    exact = 1.0 if keyword_norm in text_norm else 0.0
    arabic = 1.0 if _ARABIC_RE.search(f"{title or ''} {description or ''}") else 0.0
    return round(min(1.0, 0.55 * coverage + 0.30 * exact + 0.15 * arabic), 4)


def _run_row(
    run_id: str,
    *,
    dag_run_id: str | None,
    mode: str,
    db_config: Mapping[str, Any] | None = None,
) -> None:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO youtube_discovery_runs
                     (run_id, dag_run_id, mode, status, stats, updated_at)
                   VALUES (%s,%s,%s,'running','{}'::jsonb,NOW())
                   ON CONFLICT (run_id) DO UPDATE SET
                     dag_run_id=COALESCE(EXCLUDED.dag_run_id, youtube_discovery_runs.dag_run_id),
                     mode=EXCLUDED.mode,
                     status=CASE WHEN youtube_discovery_runs.status='completed'
                                 THEN youtube_discovery_runs.status ELSE 'running' END,
                     updated_at=NOW()""",
                (run_id, dag_run_id, mode),
            )
        conn.commit()


def prepare_collection_run(
    *,
    run_id: str,
    dag_run_id: str | None = None,
    mode: str | None = None,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Ensure schema, refresh keywords, select a bounded batch and open a run."""
    config = config or AutoCollectionConfig.from_env()
    if not config.enabled:
        return {"enabled": False, "run_id": run_id, "reason": "YOUTUBE_AUTO_ENABLED is false"}
    effective_mode = (mode or config.mode or "incremental").strip().lower()
    if effective_mode not in {"incremental", "historical"}:
        effective_mode = "incremental"
    ensure_auto_schema(db_config)
    _run_row(run_id, dag_run_id=dag_run_id, mode=effective_mode, db_config=db_config)

    # Airflow retries reuse the same run_id. Never select a different keyword
    # batch (or bump usage counters twice) when the run already has rows.
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT keyword_id AS id, keyword, normalized_keyword, source,
                          priority, window_start, window_end, status
                   FROM youtube_discovery_run_keywords
                   WHERE run_id=%s ORDER BY priority ASC, id ASC""",
                (run_id,),
            )
            existing_rows = [dict(row) for row in cur.fetchall()]
            cur.execute(
                "SELECT stats FROM youtube_discovery_runs WHERE run_id=%s", (run_id,)
            )
            run_stats = dict((cur.fetchone() or {}).get("stats") or {})
        conn.commit()
    if existing_rows:
        keyword_rows = [
            {
                "id": row.get("keyword_id") or row.get("id"),
                "keyword": row["keyword"],
                "normalized_keyword": row["normalized_keyword"],
                "language": "ar",
                "source": row.get("source") or "predefined",
                "weight": 0.0,
                "priority": int(row.get("priority") or 100),
                "status": row.get("status") or "selected",
                "window": {
                    "start": _iso(row.get("window_start")),
                    "end": _iso(row.get("window_end")),
                },
            }
            for row in existing_rows
        ]
        return {
            "enabled": True,
            "run_id": run_id,
            "dag_run_id": dag_run_id,
            "mode": effective_mode,
            "keywords": keyword_rows,
            "seeded_keywords": int(run_stats.get("seeded_keywords") or 0),
            "extraction": run_stats.get("extracted_keywords") or {},
            "resumed": True,
        }

    seeded = seed_predefined_keywords(db_config=db_config)
    extraction = extract_keywords_from_articles(
        config=config, db_config=db_config, now=now
    )
    keywords = select_keywords_for_run(
        limit=config.max_keywords_per_run,
        config=config,
        db_config=db_config,
        now=now,
    )
    current = now or _now()
    keyword_rows: list[dict[str, Any]] = []
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            for keyword in keywords:
                checkpoint = load_checkpoint(keyword["normalized_keyword"], db_config=db_config)
                window = compute_window(
                    checkpoint, mode=effective_mode, config=config, now=current
                )
                cur.execute(
                    """INSERT INTO youtube_discovery_run_keywords
                         (run_id, keyword_id, keyword, normalized_keyword, source,
                          priority, window_start, window_end, status)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'selected')
                       ON CONFLICT (run_id, normalized_keyword) DO UPDATE SET
                         keyword=EXCLUDED.keyword,
                         priority=EXCLUDED.priority,
                         window_start=EXCLUDED.window_start,
                         window_end=EXCLUDED.window_end,
                         updated_at=NOW()""",
                    (
                        run_id, keyword["id"], keyword["keyword"],
                        keyword["normalized_keyword"], keyword["source"],
                        keyword["priority"], window["start"], window["end"],
                    ),
                )
                keyword_rows.append({**keyword, "window": window, "status": "selected"})
            if keyword_rows:
                cur.execute(
                    """UPDATE youtube_discovery_runs SET
                         window_start=%s,
                         window_end=%s,
                         keywords_selected=%s,
                         stats=stats || %s::jsonb,
                         updated_at=NOW()
                       WHERE run_id=%s""",
                    (
                        min(item["window"]["start"] for item in keyword_rows),
                        max(item["window"]["end"] for item in keyword_rows),
                        len(keyword_rows),
                        json.dumps({
                            "seeded_keywords": seeded,
                            "extracted_keywords": extraction,
                        }, ensure_ascii=False),
                        run_id,
                    ),
                )
            else:
                cur.execute(
                    """UPDATE youtube_discovery_runs SET
                         keywords_selected=0,
                         stats=stats || %s::jsonb,
                         updated_at=NOW()
                       WHERE run_id=%s""",
                    (
                        json.dumps({
                            "seeded_keywords": seeded,
                            "extracted_keywords": extraction,
                            "reason": "no_enabled_keywords",
                        }, ensure_ascii=False),
                        run_id,
                    ),
                )
        conn.commit()
    return {
        "enabled": True,
        "run_id": run_id,
        "dag_run_id": dag_run_id,
        "mode": effective_mode,
        "keywords": keyword_rows,
        "seeded_keywords": seeded,
        "extraction": extraction,
    }


def _register_candidate(
    cur,
    *,
    run_id: str,
    keyword: str,
    query: str,
    video: Mapping[str, Any],
    discovery_source: str | None = None,
) -> bool:
    video_id = str(video.get("video_id") or "").strip()
    if not video_id:
        return False
    title = str(video.get("video_title") or video.get("title") or "").strip()
    description = str(video.get("description") or "").strip()
    channel_id = str(video.get("channel_id") or "").strip()
    channel_title = str(video.get("channel_title") or "").strip()
    published_at = str(video.get("published_at") or "").strip() or None
    is_short = (
        str(video.get("video_type") or "").lower() == "short"
        or "/shorts/" in str(video.get("video_url") or "").lower()
    )
    video_url = (
        f"https://www.youtube.com/shorts/{video_id}"
        if is_short
        else f"https://www.youtube.com/watch?v={video_id}"
    )
    source_label = str(
        discovery_source or video.get("discovery_source") or "youtube_data_api"
    ).strip() or "youtube_data_api"
    if video.get("channel_feed_relevance") is not None:
        relevance = float(video["channel_feed_relevance"])
    else:
        relevance = _relevance_score(keyword, title, description)
    raw = _jsonable(dict(video))
    cur.execute(
        """SELECT id, keyword, query, matched_keywords, relevance_score, status, status_reason
           FROM youtube_discovery_candidates WHERE video_id=%s FOR UPDATE""",
        (video_id,),
    )
    existing = cur.fetchone()
    if existing:
        matched = list(existing.get("matched_keywords") or [])
        if keyword not in matched:
            matched.append(keyword)
        status = str(existing.get("status") or "registered")
        status_reason = str(existing.get("status_reason") or "")
        if status not in {"indexed", "failed", "skipped"}:
            status = "registered"
            status_reason = ""
        cur.execute(
            """UPDATE youtube_discovery_candidates SET
                 run_id=%s,
                 keyword=COALESCE(NULLIF(keyword,''), %s),
                 query=COALESCE(NULLIF(query,''), %s),
                 matched_keywords=%s,
                 title=COALESCE(NULLIF(%s,''), title),
                 description=COALESCE(NULLIF(%s,''), description),
                 channel_id=COALESCE(NULLIF(%s,''), channel_id),
                 channel_title=COALESCE(NULLIF(%s,''), channel_title),
                 published_at=COALESCE(%s, published_at),
                 video_url=%s,
                 relevance_score=GREATEST(relevance_score, %s),
                 raw=%s,
                 status=%s,
                 status_reason=%s,
                 last_seen_at=NOW(),
                 updated_at=NOW()
               WHERE id=%s""",
            (
                run_id, keyword, query, Json(matched), title, description,
                channel_id, channel_title, published_at, video_url, relevance,
                Json(raw), status, status_reason, existing["id"],
            ),
        )
        return False
    cur.execute(
        """INSERT INTO youtube_discovery_candidates
             (video_id, run_id, keyword, query, matched_keywords, title, description,
              channel_id, channel_title, published_at, video_url, discovery_source,
              relevance_score, raw, status, first_seen_at, last_seen_at)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'registered',NOW(),NOW())
           ON CONFLICT (video_id) DO UPDATE SET
             run_id=EXCLUDED.run_id,
             matched_keywords=youtube_discovery_candidates.matched_keywords || EXCLUDED.matched_keywords,
             relevance_score=GREATEST(youtube_discovery_candidates.relevance_score, EXCLUDED.relevance_score),
             last_seen_at=NOW(),
             updated_at=NOW()""",
        (
            video_id, run_id, keyword, query, Json([keyword]), title, description,
            channel_id, channel_title, published_at, video_url, source_label,
            relevance, Json(raw),
        ),
    )
    return True


def discover_collection_candidates(
    prepared: Mapping[str, Any],
    *,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
    client: Any | None = None,
    channel_feed_poller: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run bounded YouTube searches + zero-quota channel /shorts & /videos polling."""
    config = config or AutoCollectionConfig.from_env()
    run_id = str(prepared.get("run_id") or "")
    if not prepared.get("enabled") or not run_id:
        return {**dict(prepared), "candidates": [], "api_requests": 0, "errors": []}
    errors: list[str] = []
    api_client = client
    if api_client is None:
        try:
            api_client = YouTubeDataAPIClient.from_local_config()
            api_client.timeout = config.api_timeout_seconds
            api_client.retries = config.api_retries
        except (YouTubeConfigurationError, OSError, ValueError) as exc:
            if not config.channel_feeds_enabled:
                raise YouTubeConfigurationError(
                    f"YouTube API is unavailable: {type(exc).__name__}: {exc}"
                ) from exc
            errors.append(f"youtube_api_unavailable: {type(exc).__name__}: {exc}"[:500])
            logger.warning("YouTube API unavailable; continuing with zero-quota channel feeds: %s", exc)
            api_client = None

    keyword_results: list[dict[str, Any]] = []
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, keyword, normalized_keyword, source, priority,
                          window_start, window_end, status, api_requests, candidates_found
                   FROM youtube_discovery_run_keywords
                   WHERE run_id=%s ORDER BY priority ASC, id ASC""",
                (run_id,),
            )
            run_keywords = [dict(row) for row in cur.fetchall()]
        conn.commit()

    for row in (run_keywords if api_client is not None else []):
        keyword = str(row["keyword"])
        normalized = str(row["normalized_keyword"])
        if str(row.get("status")) == "succeeded":
            keyword_results.append(_jsonable(row))
            continue
        if int(getattr(api_client, "request_count", 0)) >= config.max_api_requests_per_run:
            with _connect(db_config) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """UPDATE youtube_discovery_run_keywords SET
                             status='skipped', error='api_request_limit', updated_at=NOW()
                           WHERE id=%s""",
                        (row["id"],),
                    )
                conn.commit()
            keyword_results.append({**_jsonable(row), "status": "skipped", "error": "api_request_limit"})
            continue
        before_requests = int(getattr(api_client, "request_count", 0))
        try:
            result = search_videos_for_source_leads(
                api_client,
                keyword,
                max_results=config.max_results_per_keyword,
                region_code=config.region_code,
                relevance_language=config.relevance_language,
                published_after=_rfc3339(row.get("window_start")),
                published_before=_rfc3339(row.get("window_end")),
            )
            found = 0
            with _connect(db_config) as conn:
                with conn.cursor() as cur:
                    for video in result.get("videos") or []:
                        if _register_candidate(
                            cur, run_id=run_id, keyword=keyword,
                            query=str(result.get("query") or keyword), video=video,
                        ):
                            found += 1
                    cur.execute(
                        """UPDATE youtube_discovery_run_keywords SET
                             status='succeeded', api_requests=%s, candidates_found=%s,
                             error=NULL, updated_at=NOW()
                           WHERE id=%s""",
                        (int(getattr(api_client, "request_count", 0)) - before_requests,
                         len(result.get("videos") or []), row["id"]),
                    )
                conn.commit()
            record_checkpoint_success(
                normalized,
                window_start=str(row.get("window_start") or ""),
                window_end=str(row.get("window_end") or ""),
                run_id=run_id,
                db_config=db_config,
            )
            keyword_results.append({
                **_jsonable(row),
                "status": "succeeded",
                "api_requests": int(getattr(api_client, "request_count", 0)) - before_requests,
                "candidates_found": len(result.get("videos") or []),
                "new_candidates": found,
            })
        except (YouTubeApiError, OSError, ValueError) as exc:
            message = f"{keyword}: {type(exc).__name__}: {exc}"
            errors.append(message[:500])
            logger.warning("Automatic discovery failed for keyword=%s: %s", keyword, exc)
            with _connect(db_config) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """UPDATE youtube_discovery_run_keywords SET
                             status='failed', error=%s, updated_at=NOW()
                           WHERE id=%s""",
                        (message[:1000], row["id"]),
                    )
                conn.commit()
            record_checkpoint_failure(normalized, error=message, db_config=db_config)
            keyword_results.append({**_jsonable(row), "status": "failed", "error": message[:500]})
        except Exception as exc:
            message = f"{keyword}: {type(exc).__name__}: {exc}"
            errors.append(message[:500])
            logger.exception("Unexpected automatic discovery failure for keyword=%s", keyword)
            with _connect(db_config) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """UPDATE youtube_discovery_run_keywords SET
                             status='failed', error=%s, updated_at=NOW()
                           WHERE id=%s""",
                        (message[:1000], row["id"]),
                    )
                conn.commit()
            record_checkpoint_failure(normalized, error=message, db_config=db_config)
            keyword_results.append({**_jsonable(row), "status": "failed", "error": message[:500]})

    channel_feed_found = 0
    should_poll_channels = config.channel_feeds_enabled and (
        channel_feed_poller is not None or client is None
    )
    if should_poll_channels:
        try:
            if channel_feed_poller is None:
                from src.youtube_channel_feeds import poll_channel_feeds as _poller
            else:
                _poller = channel_feed_poller
            feed_result = _poller(
                limit_per_tab=config.channel_feeds_limit_per_tab,
                include_shorts=config.channel_feeds_include_shorts,
                include_videos=config.channel_feeds_include_videos,
                max_total_candidates=config.max_candidates,
                timeout_seconds=config.api_timeout_seconds,
            )
            for err in (feed_result.get("errors") or [])[:10]:
                errors.append(str(err)[:500])
            feed_videos = list(feed_result.get("videos") or [])
            if feed_videos:
                with _connect(db_config) as conn:
                    with conn.cursor() as cur:
                        for video in feed_videos:
                            ch_label = str(video.get("channel_title") or "channel_feed").strip()
                            if _register_candidate(
                                cur,
                                run_id=run_id,
                                keyword=f"channel_feed:{ch_label}",
                                query=str(video.get("channel_feed_tab") or "channel_feed"),
                                video=video,
                                discovery_source="channel_feed_ytdlp",
                            ):
                                channel_feed_found += 1
                    conn.commit()
        except Exception as exc:
            errors.append(f"channel_feeds: {type(exc).__name__}: {exc}"[:500])
            logger.warning("Zero-quota channel feed polling failed: %s", exc)

    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT COUNT(*) FILTER (WHERE status='succeeded') AS succeeded,
                          COUNT(*) FILTER (WHERE status='failed') AS failed,
                          COUNT(*) FILTER (WHERE status='skipped') AS skipped,
                          COALESCE(SUM(api_requests),0) AS api_requests,
                          COALESCE(SUM(candidates_found),0) AS candidates_found
                   FROM youtube_discovery_run_keywords WHERE run_id=%s""",
                (run_id,),
            )
            counts = dict(cur.fetchone() or {})
            cur.execute(
                """UPDATE youtube_discovery_runs SET
                     keywords_succeeded=%s,
                     keywords_failed=%s,
                     api_requests=%s,
                     candidates_found=%s,
                     errors=%s,
                     status='discovering',
                     updated_at=NOW()
                   WHERE run_id=%s""",
                (
                    int(counts.get("succeeded") or 0),
                    int(counts.get("failed") or 0),
                    int(counts.get("api_requests") or 0),
                    int(counts.get("candidates_found") or 0) + channel_feed_found,
                    Json(errors), run_id,
                ),
            )
            cur.execute(
                """SELECT * FROM youtube_discovery_candidates
                   WHERE run_id=%s
                   ORDER BY relevance_score DESC, published_at DESC NULLS LAST, id ASC
                   LIMIT %s""",
                (run_id, config.max_candidates),
            )
            candidates = [_candidate_payload(row) for row in cur.fetchall()]
        conn.commit()
    return {
        "enabled": True,
        "run_id": run_id,
        "mode": prepared.get("mode"),
        "keywords": keyword_results,
        "candidates": candidates,
        "api_requests": int(getattr(api_client, "request_count", 0)),
        "errors": errors,
    }


def _select_acquisition_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    config: AutoCollectionConfig,
    db_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ids = [str(item.get("video_id")) for item in candidates if item.get("video_id")]
    states = get_video_knowledge_states(
        ids,
        db_config=db_config,
        cooldown_hours=config.cooldown_hours,
        backoff_hours=config.retry_backoff_hours,
        max_backoff_hours=config.max_retry_backoff_hours,
    )
    reused: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    for candidate in candidates:
        video_id = str(candidate.get("video_id") or "")
        if not video_id:
            continue
        state = states.get(video_id) or {}
        retry = state.get("retry") or {}
        if state.get("already_indexed"):
            entry = {
                **dict(candidate),
                "status": "indexed",
                "status_reason": "reused_active_transcript",
                "reused": True,
                "rag_available": True,
                "transcript_id": state.get("transcript_id"),
                "source_document_id": state.get("source_document_id"),
                "article_id": state.get("article_id"),
                "language": state.get("language") or "",
                "provenance": state.get("provenance") or "",
                "timestamps_available": bool(state.get("timestamps_available")),
                "segment_count": state.get("segment_count"),
                "chunks_indexed": state.get("active_chunk_count"),
                "embedded_chunks": state.get("embedded_chunk_count"),
                "error": "",
            }
            reused.append(entry)
            continue
        if not bool(retry.get("allowed", True)):
            skipped.append({
                **dict(candidate),
                "reason": retry.get("reason") or "cooldown",
                "next_retry_at": retry.get("next_retry_at"),
            })
            continue
        if float(candidate.get("relevance_score") or 0.0) < config.min_relevance:
            skipped.append({**dict(candidate), "reason": "below_min_relevance"})
            continue
        eligible.append(dict(candidate))
    selected = eligible[: config.max_acquisitions]
    for candidate in eligible[config.max_acquisitions:]:
        skipped.append({**candidate, "reason": "max_acquisitions"})
    return {"selected": selected, "reused": reused, "skipped": skipped}


def _metadata_resolver(candidate: Mapping[str, Any]) -> Callable[[str], Mapping[str, Any]]:
    def resolve(video_id: str) -> Mapping[str, Any]:
        return {
            "video_id": video_id,
            "channel_id": candidate.get("channel_id") or "",
            "channel_title": candidate.get("channel_title") or "",
            "title": candidate.get("title") or video_id,
            "published_at": candidate.get("published_at") or "",
            "original_url": candidate.get("url") or f"https://www.youtube.com/watch?v={video_id}",
            "language": "ar",
            "metadata_source": "youtube_auto_collection",
        }

    return resolve


def _acquire_one(
    candidate: Mapping[str, Any],
    *,
    config: AutoCollectionConfig,
    db_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    video_id = str(candidate.get("video_id") or "")
    downloader = YouTubeAudioDownloader(
        audio_root=config.audio_root,
        chunk_seconds=config.audio_chunk_seconds,
        timeout_seconds=config.ffmpeg_timeout_seconds,
        max_duration_seconds=config.max_duration_seconds,
        max_filesize_mb=config.max_filesize_mb,
    )
    try:
        raw = run_public_acquisition(
            video_id,
            db_config=db_config,
            metadata_resolver=_metadata_resolver(candidate),
            allow_cohere=config.allow_cohere,
            allow_local_whisper=config.allow_local_whisper,
            max_retries=config.acquisition_max_retries,
            embedder=None,
            persist=True,
            keep_audio=config.keep_audio,
            reuse_existing=True,
            audio_downloader=downloader,
        )
    except Exception as exc:
        logger.exception("Automatic acquisition failed for video_id=%s", video_id)
        raw = {
            "video_id": video_id,
            "status": "rejected",
            "status_reason": f"acquisition_exception: {type(exc).__name__}: {exc}",
            "reused": False,
            "rag_available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        **dict(candidate),
        "status": raw.get("status") or "unknown",
        "status_reason": raw.get("status_reason") or raw.get("error") or "",
        "status_label_ar": raw.get("status_label_ar") or "",
        "reused": bool(raw.get("reused")),
        "rag_available": bool(raw.get("rag_available")),
        "transcript_id": raw.get("transcript_id"),
        "source_document_id": raw.get("source_document_id"),
        "article_id": raw.get("article_id"),
        "language": raw.get("language") or "",
        "provenance": raw.get("provenance") or "",
        "acquisition_method": raw.get("method") or "",
        "provider": raw.get("provider") or "",
        "model": raw.get("model") or "",
        "timestamps_available": bool(raw.get("timestamps_available")),
        "segment_count": raw.get("segment_count"),
        "chunks_indexed": raw.get("chunks_indexed"),
        "embedded_chunks": raw.get("embedded_chunks"),
        "error": raw.get("error") or "",
        "metadata_only": not bool(raw.get("rag_available")),
    }


def acquire_collection_candidates(
    discovered: Mapping[str, Any],
    *,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reuse indexed videos, then acquire at most max_acquisitions new ones."""
    config = config or AutoCollectionConfig.from_env()
    run_id = str(discovered.get("run_id") or "")
    candidates = list(discovered.get("candidates") or [])
    if not discovered.get("enabled") or not run_id or not candidates:
        return {
            **dict(discovered),
            "acquired": [],
            "reused": [],
            "skipped": [],
            "failed": [],
        }
    selection = _select_acquisition_candidates(
        candidates, config=config, db_config=db_config
    )
    selected = selection["selected"]
    if config.acquisition_concurrency > 1 and len(selected) > 1:
        with ThreadPoolExecutor(max_workers=config.acquisition_concurrency) as pool:
            acquired = list(pool.map(
                lambda candidate: _acquire_one(
                    candidate, config=config, db_config=db_config
                ),
                selected,
            ))
    else:
        acquired = [
            _acquire_one(candidate, config=config, db_config=db_config)
            for candidate in selected
        ]
    reused = list(selection["reused"])
    skipped = list(selection["skipped"])
    failed = [entry for entry in acquired if not entry.get("rag_available")]
    indexed = [entry for entry in acquired if entry.get("rag_available")]

    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            for entry in [*reused, *indexed, *failed]:
                cur.execute(
                    """UPDATE youtube_discovery_candidates SET
                         status=%s,
                         status_reason=%s,
                         updated_at=NOW()
                       WHERE video_id=%s""",
                    (
                        "indexed" if entry.get("rag_available") else "failed",
                        str(entry.get("status_reason") or entry.get("error") or "")[:1000],
                        entry.get("video_id"),
                    ),
                )
            for entry in skipped:
                cur.execute(
                    """UPDATE youtube_discovery_candidates SET
                         status='skipped', status_reason=%s, updated_at=NOW()
                       WHERE video_id=%s""",
                    (str(entry.get("reason") or "skipped")[:1000], entry.get("video_id")),
                )
            cur.execute(
                """UPDATE youtube_discovery_runs SET
                     acquisitions_attempted=acquisitions_attempted + %s,
                     acquisitions_indexed=acquisitions_indexed + %s,
                     acquisitions_reused=acquisitions_reused + %s,
                     acquisitions_failed=acquisitions_failed + %s,
                     candidates_registered=(
                       SELECT COUNT(*) FROM youtube_discovery_candidates WHERE run_id=%s
                     ),
                     candidates_skipped=candidates_skipped + %s,
                     updated_at=NOW()
                   WHERE run_id=%s""",
                (
                    len(selected), len(indexed), len(reused), len(failed),
                    run_id, len(skipped), run_id,
                ),
            )
        conn.commit()
    return {
        **dict(discovered),
        "acquired": [*reused, *acquired],
        "reused": reused,
        "newly_acquired": acquired,
        "skipped": skipped,
        "failed": failed,
        "indexed": [*reused, *indexed],
    }


def _embed_missing_chunks(
    transcript_id: int,
    *,
    config: AutoCollectionConfig,
    db_config: Mapping[str, Any] | None = None,
) -> int:
    try:
        from src.rag_engine import embed_texts_ollama
    except Exception:
        return 0
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, chunk_text FROM article_chunks
                   WHERE transcript_id=%s AND is_active AND embedding IS NULL
                   ORDER BY chunk_index""",
                (transcript_id,),
            )
            rows = [dict(row) for row in cur.fetchall()]
        if not rows:
            conn.commit()
            return 0
        texts = [str(row["chunk_text"]) for row in rows]
        try:
            vectors = embed_texts_ollama(texts, batch_size=config.embedding_batch_size)
        except Exception:
            logger.warning("Targeted embedding failed for transcript_id=%s", transcript_id, exc_info=True)
            conn.rollback()
            return 0
        embedded = 0
        with conn.cursor() as cur:
            for row, vector in zip(rows, vectors):
                if not vector:
                    continue
                cur.execute(
                    "UPDATE article_chunks SET embedding=%s WHERE id=%s",
                    (list(vector), row["id"]),
                )
                embedded += 1
        conn.commit()
    return embedded


def validate_collection_run(
    acquired: Mapping[str, Any],
    *,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify chunks, embeddings and eligible-RAG visibility for new videos."""
    config = config or AutoCollectionConfig.from_env()
    run_id = str(acquired.get("run_id") or "")
    entries = list(acquired.get("acquired") or [])
    if not acquired.get("enabled") or not run_id:
        return {**dict(acquired), "validated": [], "stats": {}}
    validated: list[dict[str, Any]] = []
    for entry in entries:
        transcript_id = entry.get("transcript_id")
        article_id = entry.get("article_id")
        if not entry.get("rag_available") or not transcript_id:
            validated.append({**entry, "validated": False})
            continue
        with _connect(db_config) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT COUNT(*) FILTER (WHERE is_active) AS chunks,
                              COUNT(*) FILTER (WHERE is_active AND embedding IS NOT NULL) AS embedded
                       FROM article_chunks WHERE transcript_id=%s""",
                    (transcript_id,),
                )
                counts = dict(cur.fetchone() or {})
                cur.execute(
                    "SELECT EXISTS(SELECT 1 FROM eligible_rag_articles WHERE id=%s) AS eligible",
                    (article_id,),
                )
                eligible = bool((cur.fetchone() or {}).get("eligible"))
            conn.commit()
        chunks = int(counts.get("chunks") or 0)
        embedded = int(counts.get("embedded") or 0)
        if chunks and embedded < chunks:
            embedded += _embed_missing_chunks(
                int(transcript_id), config=config, db_config=db_config
            )
            with _connect(db_config) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """SELECT COUNT(*) FILTER (WHERE is_active) AS chunks,
                                  COUNT(*) FILTER (WHERE is_active AND embedding IS NOT NULL) AS embedded
                           FROM article_chunks WHERE transcript_id=%s""",
                        (transcript_id,),
                    )
                    counts = dict(cur.fetchone() or {})
                conn.commit()
            chunks = int(counts.get("chunks") or 0)
            embedded = int(counts.get("embedded") or 0)
        ok = bool(chunks > 0 and embedded > 0 and eligible)
        validated.append({
            **entry,
            "chunks_indexed": chunks,
            "embedded_chunks": embedded,
            "eligible_rag": eligible,
            "validated": ok,
            "rag_available": ok,
            "status": "indexed" if ok else "failed",
            "status_reason": (
                "validated_and_indexed" if ok
                else "no_active_chunks" if chunks == 0
                else "chunks_not_embedded" if embedded == 0
                else "not_eligible_for_rag"
            ),
            "metadata_only": not ok,
        })
        if not ok:
            with _connect(db_config) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """UPDATE youtube_discovery_candidates SET
                             status='failed', status_reason=%s, updated_at=NOW()
                           WHERE video_id=%s""",
                        (
                            "no_active_chunks" if chunks == 0
                            else "chunks_not_embedded" if embedded == 0
                            else "not_eligible_for_rag",
                            entry.get("video_id"),
                        ),
                    )
                conn.commit()
    indexed = sum(1 for entry in validated if entry.get("rag_available"))
    failed = len(validated) - indexed
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """UPDATE youtube_discovery_runs SET
                     acquisitions_indexed=%s,
                     acquisitions_failed=%s,
                     stats=stats || %s::jsonb,
                     updated_at=NOW()
                   WHERE run_id=%s""",
                (
                    indexed, failed,
                    json.dumps({"validation": {
                        "validated": len(validated),
                        "indexed": indexed,
                        "failed": failed,
                    }}, ensure_ascii=False),
                    run_id,
                ),
            )
        conn.commit()
    return {
        **dict(acquired),
        "validated": validated,
        "stats": {"validated": len(validated), "indexed": indexed, "failed": failed},
    }


def finalize_collection_run(
    validated: Mapping[str, Any],
    *,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Close the run row with durable counters and a final status."""
    config = config or AutoCollectionConfig.from_env()
    run_id = str(validated.get("run_id") or "")
    if not validated.get("enabled") or not run_id:
        return dict(validated)
    try:
        from src.youtube_source_discovery import purge_expired_api_discovery_cache
        purge_expired_api_discovery_cache()
    except Exception:
        logger.debug("Could not purge expired YouTube API discovery cache", exc_info=True)
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT COUNT(*) AS candidates,
                          COUNT(*) FILTER (WHERE status='indexed') AS indexed,
                          COUNT(*) FILTER (WHERE status='failed') AS failed,
                          COUNT(*) FILTER (WHERE status='skipped') AS skipped
                   FROM youtube_discovery_candidates WHERE run_id=%s""",
                (run_id,),
            )
            candidate_counts = dict(cur.fetchone() or {})
            cur.execute(
                """SELECT COUNT(*) AS selected,
                          COUNT(*) FILTER (WHERE status='succeeded') AS succeeded,
                          COUNT(*) FILTER (WHERE status='failed') AS failed,
                          COUNT(*) FILTER (WHERE status='skipped') AS skipped
                   FROM youtube_discovery_run_keywords WHERE run_id=%s""",
                (run_id,),
            )
            keyword_counts = dict(cur.fetchone() or {})
            cur.execute("SELECT * FROM youtube_discovery_runs WHERE run_id=%s", (run_id,))
            run = dict(cur.fetchone() or {})
            stats = dict(run.get("stats") or {})
            stats.update({
                "candidate_counts": {key: int(value or 0) for key, value in candidate_counts.items()},
                "keyword_counts": {key: int(value or 0) for key, value in keyword_counts.items()},
                "finished_at": _now().isoformat(),
            })
            succeeded = int(keyword_counts.get("succeeded") or 0)
            failed_keywords = int(keyword_counts.get("failed") or 0)
            status = "completed"
            if failed_keywords and not succeeded:
                status = "failed"
            elif failed_keywords:
                status = "completed_with_errors"
            cur.execute(
                """UPDATE youtube_discovery_runs SET
                     status=%s,
                     candidates_registered=%s,
                     candidates_skipped=%s,
                     stats=%s,
                     finished_at=NOW(),
                     updated_at=NOW()
                   WHERE run_id=%s""",
                (
                    status,
                    int(candidate_counts.get("candidates") or 0),
                    int(candidate_counts.get("skipped") or 0),
                    Json(stats), run_id,
                ),
            )
        conn.commit()
    return {
        **dict(validated),
        "status": status,
        "stats": stats,
        "candidate_counts": {key: int(value or 0) for key, value in candidate_counts.items()},
        "keyword_counts": {key: int(value or 0) for key, value in keyword_counts.items()},
    }


def run_full_collection(
    *,
    run_id: str,
    dag_run_id: str | None = None,
    mode: str | None = None,
    config: AutoCollectionConfig | None = None,
    db_config: Mapping[str, Any] | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Convenience entry point for CLI checks and integration tests."""
    config = config or AutoCollectionConfig.from_env()
    prepared = prepare_collection_run(
        run_id=run_id, dag_run_id=dag_run_id, mode=mode,
        config=config, db_config=db_config,
    )
    discovered = discover_collection_candidates(
        prepared, config=config, db_config=db_config, client=client
    )
    acquired = acquire_collection_candidates(
        discovered, config=config, db_config=db_config
    )
    validated = validate_collection_run(acquired, config=config, db_config=db_config)
    return finalize_collection_run(validated, config=config, db_config=db_config)


def list_runs(
    *, limit: int = 20, db_config: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT * FROM youtube_discovery_runs
                   ORDER BY started_at DESC LIMIT %s""",
                (max(1, min(100, limit)),),
            )
            rows = [dict(row) for row in cur.fetchall()]
    return [_jsonable(row) for row in rows]


def get_run(
    run_id: str, *, db_config: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    with _connect(db_config) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM youtube_discovery_runs WHERE run_id=%s", (run_id,))
            row = cur.fetchone()
            if not row:
                return None
            result = dict(row)
            cur.execute(
                """SELECT keyword, normalized_keyword, source, priority,
                          window_start, window_end, status, api_requests,
                          candidates_found, error
                   FROM youtube_discovery_run_keywords WHERE run_id=%s
                   ORDER BY priority ASC, id ASC""",
                (run_id,),
            )
            result["keywords"] = [dict(item) for item in cur.fetchall()]
            cur.execute(
                """SELECT video_id, keyword, title, channel_title, published_at,
                          relevance_score, status, status_reason
                   FROM youtube_discovery_candidates WHERE run_id=%s
                   ORDER BY relevance_score DESC, id ASC LIMIT 100""",
                (run_id,),
            )
            result["candidates"] = [dict(item) for item in cur.fetchall()]
    return _jsonable(result)


__all__ = [
    "acquire_collection_candidates",
    "discover_collection_candidates",
    "finalize_collection_run",
    "get_run",
    "list_runs",
    "prepare_collection_run",
    "run_full_collection",
    "validate_collection_run",
]
