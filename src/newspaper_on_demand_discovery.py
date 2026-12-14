"""Consent-gated on-demand newspaper discovery.

The chatbot already retrieves from indexed newspaper articles.  When that
retrieval is insufficient, this module discovers a small number of additional
public newspaper articles, persists them through the same transform -> Gold ->
Postgres -> RAG indexing pipeline used by the scheduled scraper, and lets the
caller run a second retrieval pass.

Nothing here runs before the user approves the persisted request.  Discovery is
bounded, deduplicated by canonical URL, and idempotent: an article that is
already in Postgres is reused instead of fetched again.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

import psycopg2
from psycopg2.extras import RealDictCursor

from src.db_loader import get_db_config
from src.rag_evidence_assessment import QuestionTerms, normalize_text
from src.scraper import (
    clean_text,
    extract_full_article_details,
    fetch_url_content,
    infer_source_name,
    normalize_url,
    parse_xml_rss_items,
)
from src.storage import get_base_dir

logger = logging.getLogger("egypt_news.newspaper_on_demand")

_KNOWN_SOURCE_NAMES = {
    "youm7.com": "اليوم السابع",
    "masrawy.com": "مصراوي",
    "almasryalyoum.com": "المصري اليوم",
    "shorouknews.com": "الشروق",
    "cairo24.com": "القاهرة 24",
    "elwatannews.com": "الوطن",
    "elbalad.news": "صدى البلد",
    "dostor.org": "الدستور",
    "ahram.org.eg": "الأهرام",
    "vetogate.com": "فيتو",
    "almalnews.com": "المال",
    "akhbarelyom.com": "أخبار اليوم",
    "el-balad.com": "صدى البلد",
    "egypttelegraph.com": "مصراوي",
    "nedaelwatan.com": "ندى الوطن",
    "youlyou.com": "يوليو",
    "bbc.com": "بي بي سي",
    "skynewsarabia.com": "سكاي نيوز عربية",
    "alarabiya.net": "العربية",
    "rt.com": "آر تي",
    "reuters.com": "رويترز",
}
_RETRIEVAL_BOOST_PUBLISHER_DOMAINS = frozenset({
    "youm7.com", "masrawy.com", "almasryalyoum.com", "shorouknews.com", "cairo24.com",
})


def _publisher_quality_score(url: str) -> float:
    """Reuse the established +0.10 publisher reputation signal from RAG ranking.

    The score is a ranking bonus only. It does not exclude international or
    unfamiliar outlets; relevance and date filters remain independent gates.
    """
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    trusted = any(host == domain or host.endswith("." + domain)
                  for domain in _RETRIEVAL_BOOST_PUBLISHER_DOMAINS)
    return 0.10 if trusted else 0.0


def rank_newspaper_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stable candidate ordering using the existing publisher boost only."""
    return sorted(
        candidates,
        key=lambda item: float(
            item.get("publisher_quality_score")
            if item.get("publisher_quality_score") is not None
            else _publisher_quality_score(str(item.get("url") or ""))
        ),
        reverse=True,
    )


def _allowed_newspaper_domains() -> tuple[str, ...] | None:
    """Return configured publisher domain allowlist if enforced via env."""
    raw = str(os.environ.get("NEWSPAPER_DISCOVERY_ALLOWED_DOMAINS", "")).strip()
    if raw == "*":
        return None
    if raw:
        return tuple(d.strip().lower() for d in raw.split(",") if d.strip())
    return None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    try:
        value = int(str(os.environ.get(name, "")).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class NewspaperDiscoveryConfig:
    # Off unless the deployment explicitly enables consent-gated newspaper
    # acquisition. The scheduled scraper is unaffected.
    enabled: bool = False
    max_queries: int = 3
    max_candidates: int = 12
    max_acquisitions: int = 4
    max_results_per_query: int = 15
    min_text_chars: int = 180
    timeout_seconds: int = 20

    @classmethod
    def from_env(cls) -> "NewspaperDiscoveryConfig":
        return cls(
            # Consent is always required. This switch only disables the
            # capability for deployments that do not want any network search.
            enabled=_env_bool("NEWSPAPER_ON_DEMAND_ENABLED", False),
            max_queries=_env_int("NEWSPAPER_DISCOVERY_MAX_QUERIES", 3, minimum=1, maximum=5),
            max_candidates=_env_int("NEWSPAPER_DISCOVERY_MAX_CANDIDATES", 12, minimum=1, maximum=30),
            max_acquisitions=_env_int("NEWSPAPER_DISCOVERY_MAX_ACQUISITIONS", 4, minimum=0, maximum=8),
            max_results_per_query=_env_int(
                "NEWSPAPER_DISCOVERY_MAX_RESULTS_PER_QUERY", 15, minimum=1, maximum=50
            ),
            min_text_chars=_env_int("NEWSPAPER_DISCOVERY_MIN_TEXT_CHARS", 180, minimum=80, maximum=2000),
            timeout_seconds=_env_int("NEWSPAPER_DISCOVERY_TIMEOUT_SECONDS", 20, minimum=5, maximum=90),
        )

    @property
    def acquisition_enabled(self) -> bool:
        return self.enabled and self.max_acquisitions > 0


def should_attempt_newspaper_discovery(
    *,
    config: NewspaperDiscoveryConfig,
    source_types: tuple[str, ...] | None,
    intent: str,
    terms: QuestionTerms,
) -> tuple[bool, str]:
    """Decide whether consent-gated newspaper discovery may be offered."""
    if not config.enabled:
        return False, "disabled"
    if source_types is not None and "newspaper" not in source_types:
        return False, "source_filter"
    if intent != "news_search":
        return False, "intent"
    if terms.markers:
        return False, "explicit_marker"
    if not terms.has_specific_terms:
        return False, "no_specific_terms"
    return True, "insufficient_evidence"


def _search_queries(question: str, terms: QuestionTerms) -> list[str]:
    from src.arabic_query import strip_conversational_framing, understand_query

    queries: list[str] = []
    understanding = understand_query(question)
    if understanding.broad_domain and understanding.search_formulations:
        for form in understanding.search_formulations:
            if form and form not in queries:
                queries.append(form)
    # Prefer clean extracted subject/claim terms so conversational framing
    # never crowds out Bing News results.
    subject_parts = list(terms.claim_terms[:3]) + list(terms.subject_terms or terms.entity_terms)
    dedup_parts: list[str] = []
    for part in subject_parts:
        if part and part not in dedup_parts:
            dedup_parts.append(part)
    subject = re.sub(r"\s+", " ", " ".join(dedup_parts)).strip()
    if subject and subject not in queries:
        queries.append(subject)
    cleaned_question = strip_conversational_framing(question) or re.sub(
        r"\s+", " ", str(question or "")
    ).strip(" ؟?!.،")
    if cleaned_question and cleaned_question not in queries:
        queries.append(cleaned_question)
    return queries[:3]


def _bing_news_url(query: str) -> str:
    return (
        "https://www.bing.com/news/search?q="
        + urllib.parse.quote(query)
        + "&format=rss&setlang=ar&cc=EG"
    )


def _publisher_url(raw_url: str) -> str:
    """Bing RSS wraps publisher links in an apiclick redirect with a url= param."""
    from src.url_safety import UnsafeURLError, validate_public_http_url

    parsed = urllib.parse.urlsplit(raw_url or "")
    target = raw_url
    if parsed.netloc.endswith("bing.com") and parsed.path.lower().endswith("apiclick.aspx"):
        values = urllib.parse.parse_qs(parsed.query).get("url") or []
        if values:
            target = urllib.parse.unquote(values[0])
    try:
        validate_public_http_url(
            target,
            allowed_domains=_allowed_newspaper_domains(),
            resolve_dns=False,
        )
    except UnsafeURLError:
        return ""
    return target


def _source_name_for_url(url: str) -> str:
    host = (urllib.parse.urlsplit(url).netloc or "").lower()
    for domain, name in _KNOWN_SOURCE_NAMES.items():
        if host == domain or host.endswith("." + domain):
            return name
    return infer_source_name(url)


def _candidate_is_relevant(title: str, summary: str, terms: QuestionTerms) -> bool:
    haystack = normalize_text(f"{title} {summary}")
    subjects = [normalize_text(term) for term in (terms.subject_terms or terms.entity_terms) if term]
    if not subjects:
        return True
    return any(subject and subject in haystack for subject in subjects)


def _parse_iso_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        try:
            from email.utils import parsedate_to_datetime
            return parsedate_to_datetime(raw)
        except Exception:
            return None


def _within_date_bounds(
    published_at: str | None,
    published_after: str | None,
    published_before: str | None,
) -> bool:
    if not published_after and not published_before:
        return True
    cand = _parse_iso_dt(published_at)
    if cand is None:
        return True
    after_dt = _parse_iso_dt(published_after)
    before_dt = _parse_iso_dt(published_before)
    if cand.tzinfo is None and (after_dt and after_dt.tzinfo or before_dt and before_dt.tzinfo):
        from datetime import timezone as _tz
        cand = cand.replace(tzinfo=_tz.utc)
    if after_dt is not None and cand < after_dt:
        return False
    if before_dt is not None and cand > before_dt:
        return False
    return True


def _existing_matching_articles(
    terms: QuestionTerms,
    *,
    db_config: Mapping[str, Any],
    limit: int = 3,
    published_after: str | None = None,
    published_before: str | None = None,
) -> list[dict[str, Any]]:
    subjects = [term for term in (terms.subject_terms or terms.entity_terms) if term][:3]
    if not subjects:
        return []
    # Require ALL primary subject terms (up to 2) rather than a loose single-word OR
    # so unrelated articles do not prematurely abort Bing News discovery.
    clauses = ["aa.title ILIKE %s" for _ in subjects[:2]]
    params: list[Any] = [f"%{subject}%" for subject in subjects[:2]]
    if published_after:
        clauses.append("aa.published_at >= %s::timestamptz")
        params.append(published_after)
    if published_before:
        clauses.append("aa.published_at <= %s::timestamptz")
        params.append(published_before)
    params.append(limit)
    where_sql = " AND ".join(clauses)
    with psycopg2.connect(**dict(db_config), cursor_factory=RealDictCursor, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""SELECT aa.id, aa.title, aa.canonical_url, aa.source_name, aa.published_at
                    FROM eligible_gold_articles aa
                    WHERE {where_sql}
                    ORDER BY aa.published_at DESC NULLS LAST
                    LIMIT %s""",
                params,
            )
            rows = []
            for row in cur.fetchall():
                item = dict(row)
                published_at = item.get("published_at")
                if isinstance(published_at, datetime):
                    item["published_at"] = published_at.isoformat()
                rows.append(item)
            return rows


def _existing_urls(urls: list[str], *, db_config: Mapping[str, Any]) -> set[str]:
    if not urls:
        return set()
    with psycopg2.connect(**dict(db_config), cursor_factory=RealDictCursor, connect_timeout=10) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT canonical_url FROM analyzed_articles WHERE canonical_url = ANY(%s)",
                (urls,),
            )
            return {str(row["canonical_url"]) for row in cur.fetchall()}


def _search_candidates(
    queries: list[str],
    *,
    terms: QuestionTerms,
    config: NewspaperDiscoveryConfig,
    published_after: str | None = None,
    published_before: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    errors: list[str] = []
    for query in queries[: config.max_queries]:
        feed_url = _bing_news_url(query)
        try:
            content = fetch_url_content(feed_url, timeout=config.timeout_seconds)
        except Exception as exc:
            errors.append(f"search:{type(exc).__name__}")
            continue
        if not content:
            errors.append("search:empty_response")
            continue
        per_query_count = 0
        for item in parse_xml_rss_items(content, feed_url):
            if per_query_count >= config.max_results_per_query:
                break
            per_query_count += 1
            publisher_url = _publisher_url(str(item.get("item_url") or ""))
            canonical = normalize_url(publisher_url)
            if not canonical or canonical in seen:
                continue
            raw_pub = item.get("raw_published_at") or ""
            if not _within_date_bounds(raw_pub, published_after, published_before):
                continue
            title = clean_text(item.get("raw_title") or "")
            summary = clean_text(item.get("raw_summary") or "")
            if not _candidate_is_relevant(title, summary, terms):
                continue
            seen.add(canonical)
            candidates.append(
                {
                    "url": publisher_url,
                    "canonical_url": canonical,
                    "title": title,
                    "summary": summary,
                    "published_at": raw_pub,
                    "feed_url": feed_url,
                    "query": query,
                    "publisher_quality_score": _publisher_quality_score(publisher_url),
                }
            )
            if len(candidates) >= config.max_candidates:
                return rank_newspaper_candidates(candidates), errors
    # Stable sort keeps Bing's within-tier freshness/order while giving the
    # same known-publisher bonus used by hybrid retrieval.
    return rank_newspaper_candidates(candidates), errors


def _build_silver_record(
    candidate: Mapping[str, Any],
    details: Mapping[str, Any],
    *,
    run_id: str,
) -> dict[str, Any]:
    source_name = _source_name_for_url(str(candidate["url"]))
    title = clean_text(str(details.get("title") or candidate.get("title") or ""))
    summary = clean_text(str(details.get("summary") or candidate.get("summary") or ""))
    article_text = str(details.get("article_text") or "") or summary
    published_at = (
        str(details.get("published_at") or "")
        or str(candidate.get("published_at") or "")
        or datetime.now().isoformat(timespec="seconds")
    )
    canonical = str(candidate["canonical_url"])
    hash_input = f"{source_name}|{title}|{article_text[:500]}".encode("utf-8", errors="ignore")
    return {
        "source_name": source_name,
        "source_input_url": str(candidate["url"]),
        "feed_url": str(candidate.get("feed_url") or ""),
        "canonical_url": canonical,
        "title": title,
        "summary": summary,
        "article_text": article_text,
        "category_from_site": str(details.get("category") or ""),
        "image_url": str(details.get("image_url") or ""),
        "published_at": published_at,
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "language": "ar",
        "content_hash": hashlib.sha256(hash_input).hexdigest(),
        "processing_status": "new",
        "ingestion_run_id": run_id,
    }


def _persist_and_index(
    silver_records: list[dict[str, Any]],
    *,
    run_id: str,
    db_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Transform, analyze, load, and embed new articles in an isolated folder.

    The scheduled Silver master intentionally prunes articles older than two
    weeks.  On-demand historical discovery must not be pruned, so this path uses
    its own input/Gold directory while reusing the same analyzer and loader.
    """
    from src.transform import transform_batch

    transformed = transform_batch(silver_records, max_age_days=0)
    usable = [
        record
        for record in transformed
        if record.get("processing_status") != "dropped_short"
        and record.get("canonical_url")
    ]
    if not usable:
        return {"analyzed": 0, "loaded": 0, "embedded": 0, "reason": "no_usable_text"}

    base_dir = get_base_dir()
    on_demand_dir = base_dir / "data" / "on_demand" / run_id
    gold_dir = on_demand_dir / "gold"
    gold_dir.mkdir(parents=True, exist_ok=True)
    input_path = on_demand_dir / "llm_input_articles.json"
    input_payload = [
        {
            "source_name": row.get("source_name", ""),
            "title": row.get("title", ""),
            "article_text": row.get("article_text", ""),
            "published_at": row.get("published_at", ""),
            "canonical_url": row.get("canonical_url", ""),
        }
        for row in usable
        if (row.get("article_text") or "").strip()
    ]
    input_path.write_text(json.dumps(input_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    from src.llm_analyzer import run_gold_analysis_batch

    analysis = run_gold_analysis_batch(
        max_articles_per_run=len(input_payload),
        input_path=input_path,
        gold_dir=gold_dir,
    )
    gold_json = gold_dir / "gold_analyzed_articles.json"
    if not gold_json.exists():
        return {
            "analyzed": analysis.get("newly_analyzed", 0),
            "loaded": 0,
            "embedded": 0,
            "reason": "no_gold_output",
        }

    from src.db_loader import load_gold_articles_to_postgres

    load_stats = load_gold_articles_to_postgres(
        gold_json_path=gold_json,
        # Keep this acquisition isolated from the scheduled Gold outputs; the
        # loader skips these paths when they do not exist.
        alerts_json_path=gold_dir / "high_impact_alerts.json",
        clusters_json_path=gold_dir / "story_clusters.json",
        digest_json_path=gold_dir / "daily_digest.json",
        failures_json_path=gold_dir / "llm_failures.json",
        db_config=dict(db_config),
    )

    from src.rag_engine import sync_rag_chunks_and_embeddings

    index_stats = sync_rag_chunks_and_embeddings(db_config=dict(db_config))
    return {
        "analyzed": analysis.get("newly_analyzed", 0),
        "loaded": load_stats.get("articles_upserted", 0),
        "embedded": index_stats.get("chunks_embedded", 0),
        "chunks": index_stats.get("chunks_inserted_or_updated", 0),
        "gold_json_path": str(gold_json),
    }


def discover_and_acquire_newspapers(
    question: str,
    *,
    terms: QuestionTerms,
    config: NewspaperDiscoveryConfig,
    db_config: Mapping[str, Any],
    trace_id: str = "",
    published_after: str | None = None,
    published_before: str | None = None,
    exclude_article_ids: Any | None = None,
) -> dict[str, Any]:
    """Discover and persist a bounded set of newspaper articles after approval."""
    result: dict[str, Any] = {
        "used": False,
        "enabled": bool(config.enabled),
        "queries": [],
        "candidates": 0,
        "selected": [],
        "acquired": [],
        "reused": [],
        "skipped": [],
        "errors": [],
        "evidence_after_discovery": False,
        "reason": "",
    }
    if not config.acquisition_enabled:
        result["reason"] = "disabled"
        return result

    excluded_ids = {int(aid) for aid in (exclude_article_ids or ()) if aid is not None}
    existing = _existing_matching_articles(
        terms,
        db_config=db_config,
        published_after=published_after,
        published_before=published_before,
    )
    # Never short-circuit Bing News discovery solely on articles that were
    # already retrieved and judged insufficient in Pass 1.
    unseen_existing = [row for row in existing if row.get("id") not in excluded_ids]
    if unseen_existing:
        result.update(
            {
                "used": True,
                "reused": unseen_existing,
                "reason": "reused_existing_newspaper_evidence",
                # The caller must still verify the reused rows with a second
                # retrieval/assessment pass.
                "evidence_after_discovery": False,
            }
        )
        return result

    queries = _search_queries(question, terms)
    result["queries"] = queries
    candidates, errors = _search_candidates(
        queries,
        terms=terms,
        config=config,
        published_after=published_after,
        published_before=published_before,
    )
    result["errors"].extend(errors)
    result["candidates"] = len(candidates)
    if not candidates:
        result["reason"] = "no_candidates"
        return result

    known_urls = _existing_urls([c["canonical_url"] for c in candidates], db_config=db_config)
    selected = [c for c in candidates if c["canonical_url"] not in known_urls]
    for candidate in candidates:
        if candidate["canonical_url"] in known_urls:
            result["reused"].append(
                {
                    "url": candidate["url"],
                    "title": candidate["title"],
                    "reason": "already_indexed",
                }
            )
    selected = selected[: config.max_acquisitions]
    result["selected"] = [
        {
            "url": c["url"],
            "title": c["title"],
            "published_at": c["published_at"],
            "publisher_quality_score": float(c.get("publisher_quality_score") or 0.0),
        }
        for c in selected
    ]
    if not selected:
        result["reason"] = "all_candidates_already_indexed"
        result["used"] = bool(result["reused"])
        result["evidence_after_discovery"] = bool(result["reused"])
        return result

    run_id = f"ondemand_{trace_id or datetime.now().strftime('%Y%m%d%H%M%S')}"
    silver_records: list[dict[str, Any]] = []
    for candidate in selected:
        try:
            details = extract_full_article_details(
                str(candidate["url"]), timeout=config.timeout_seconds
            )
            record = _build_silver_record(candidate, details, run_id=run_id)
            if len(record["article_text"]) < config.min_text_chars:
                result["skipped"].append(
                    {
                        "url": candidate["url"],
                        "title": candidate["title"],
                        "reason": "text_too_short",
                    }
                )
                continue
            silver_records.append(record)
        except Exception as exc:
            result["errors"].append(
                f"acquire:{candidate['canonical_url']}:{type(exc).__name__}"
            )

    if not silver_records:
        result["reason"] = "no_article_text"
        return result

    try:
        index_stats = _persist_and_index(
            silver_records, run_id=run_id, db_config=db_config
        )
    except Exception as exc:
        logger.exception("Newspaper on-demand indexing failed")
        result["errors"].append(f"index:{type(exc).__name__}:{exc}")
        result["reason"] = "indexing_failed"
        return result

    result["used"] = True
    result["reason"] = "acquired_and_indexed"
    result["indexing"] = index_stats
    result["acquired"] = [
        {
            "url": record["canonical_url"],
            "title": record["title"],
            "source_name": record["source_name"],
            "published_at": record["published_at"],
            "status": "indexed",
            "rag_available": bool(index_stats.get("loaded") or index_stats.get("chunks")),
        }
        for record in silver_records
    ]
    result["evidence_after_discovery"] = any(
        entry.get("rag_available") for entry in result["acquired"]
    )
    return result


__all__ = [
    "NewspaperDiscoveryConfig",
    "discover_and_acquire_newspapers",
    "should_attempt_newspaper_discovery",
]
