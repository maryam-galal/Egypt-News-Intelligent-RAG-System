"""Bounded, retrieval-triggered YouTube discovery and transcript acquisition.

This module is only called after existing newspaper/transcript evidence has
been assessed as insufficient. It uses the existing YouTube Data API client,
the existing public transcript pipeline, and the existing RAG index. Video
titles and descriptions are used only for candidate ranking; they are never
returned as answer evidence.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

import psycopg2
from psycopg2.extras import RealDictCursor

from src.date_window import historical_event_anchor
from src.db_loader import get_db_config
from src.arabic_query import (
    classify_news_domain,
    detect_channel_or_publisher,
    detect_resource_intent,
    is_gold_price_question,
    strip_conversational_framing,
)
from src.llm_analyzer import EGYPT_GOVERNORATES
from src.location_reference import institutional_governorates
from src.public_transcript_pipeline import (
    get_video_knowledge_states,
    run_public_acquisition,
)
from src.rag_evidence_assessment import (
    QuestionTerms,
    extract_question_terms,
    is_gaming_non_news_youtube_text,
    is_sensational_tabloid_youtube_text,
    normalize_text,
    stem_token,
    term_coverage,
    youtube_clickbait_risk_score,
)
from src.rag_trace import trace_log
from src.youtube_api_metadata import (
    YouTubeApiError,
    YouTubeConfigurationError,
    YouTubeDataAPIClient,
)
from src.youtube_metadata_search import search_cached_youtube_metadata
from src.youtube_on_demand_config import OnDemandDiscoveryConfig
from src.youtube_source_discovery import (
    search_videos_for_source_leads,
    write_api_discovery_cache,
)

logger = logging.getLogger("egypt_news.youtube_on_demand_discovery")

_CACHE_LOCK = threading.Lock()
_SEARCH_CACHE: dict[tuple[str, int, str], tuple[float, dict[str, Any]]] = {}

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|[\u0600-\u06FF]+")


def clear_discovery_cache() -> None:
    with _CACHE_LOCK:
        _SEARCH_CACHE.clear()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _cache_get(key: tuple[str, int, str]) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        cached = _SEARCH_CACHE.get(key)
        if cached is None:
            return None
        expires_at, value = cached
        if time.monotonic() >= expires_at:
            _SEARCH_CACHE.pop(key, None)
            return None
        return value


def _cache_set(key: tuple[str, int, str], value: dict[str, Any], ttl_seconds: float) -> None:
    with _CACHE_LOCK:
        _SEARCH_CACHE[key] = (time.monotonic() + max(1.0, ttl_seconds), value)


@dataclass
class VideoCandidate:
    video_id: str
    title: str
    description: str = ""
    channel_id: str = ""
    channel_title: str = ""
    published_at: str = ""
    original_url: str = ""
    query: str = ""
    discovery_source: str = "youtube_data_api"
    lexical_score: float = 0.0
    semantic_score: float = 0.0
    reliability_score: float = 0.5
    freshness_score: float = 0.0
    language_score: float = 0.5
    final_score: float = 0.0
    gold_question: bool = False
    gold_reporting_score: float = 0.0
    gold_egypt_score: float = 0.0
    gold_vlog_penalty: bool = False
    already_indexed: bool = False
    acquisition_status: str | None = None
    retry_allowed: bool = True
    retry_reason: str = "unknown"
    next_retry_at: str | None = None
    metadata_only: bool = True
    reason: str = "metadata_only"

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.description}".strip()

    def metadata(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "channel_id": self.channel_id,
            "channel_title": self.channel_title,
            "title": self.title,
            "published_at": self.published_at,
            "original_url": self.original_url or f"https://www.youtube.com/watch?v={self.video_id}",
            "language": "ar" if self.language_score >= 0.9 else "",
            "metadata_source": "youtube_on_demand_discovery",
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "channel_id": self.channel_id,
            "channel_title": self.channel_title,
            "published_at": self.published_at,
            "url": self.original_url or f"https://www.youtube.com/watch?v={self.video_id}",
            "query": self.query,
            "discovery_source": self.discovery_source,
            "final_score": round(float(self.final_score), 4),
            "lexical_score": round(float(self.lexical_score), 4),
            "semantic_score": round(float(self.semantic_score), 4),
            "reliability_score": round(float(self.reliability_score), 4),
            "freshness_score": round(float(self.freshness_score), 4),
            "language_score": round(float(self.language_score), 4),
            "gold_question": self.gold_question,
            "gold_reporting_score": round(float(self.gold_reporting_score), 4),
            "gold_egypt_score": round(float(self.gold_egypt_score), 4),
            "gold_vlog_penalty": self.gold_vlog_penalty,
            "already_indexed": self.already_indexed,
            "acquisition_status": self.acquisition_status,
            "retry_allowed": self.retry_allowed,
            "retry_reason": self.retry_reason,
            "next_retry_at": self.next_retry_at,
            "analyzed": False,
            "metadata_only": True,
            "reason": "metadata_only",
        }


@dataclass(frozen=True)
class DiscoveryQuery:
    """One generated YouTube query plus the deterministic reason it exists."""

    query: str
    reason: str


@dataclass
class DiscoveryBatch:
    queries: list[str] = field(default_factory=list)
    query_plan: list[dict[str, str]] = field(default_factory=list)
    candidates: list[VideoCandidate] = field(default_factory=list)
    api_used: bool = False
    cache_hits: int = 0
    errors: list[str] = field(default_factory=list)


_LOCATION_FILLER_WORDS = frozenset({
    "محافظه", "محافظة", "مدينه", "مدينة", "مركز", "مركز", "حي", "حى",
    "قريه", "قرية", "منطقه", "منطقة", "اخبار", "أخبار", "آخر", "اخر",
    "احدث", "أحدث", "اليوم", "النهارده", "النهاردة", "حاليا", "حالياً",
})

_FUEL_TERMS = frozenset({"بنزين", "سولار", "وقود", "مازوت", "كيروسين"})
_PRICE_TERMS = frozenset({"سعر", "اسعار", "أسعار", "بكام", "تسعيره", "تسعيرة"})

# Egypt is the collection scope, not a topic. Keeping it as a topic word turns
# "أخبار الصحة في مصر" into the meaningless query "مصر آخر الأخبار".
_EGYPT_COUNTRY_WORDS = frozenset({"مصر", "مصري", "مصريه", "المصريه", "بمصر"})


_DISPLAY_STEM_SUFFIXES = ("ات", "ون", "ين", "ها", "هم", "نا")


def _display_stems(word: str) -> set[str]:
    """Return the word stem plus conservative plural/pronoun variants.

    The evidence stemmer intentionally keeps ``توقعات`` distinct from
    ``توقع``, but search-query generation only needs a readable phrase. The
    suffix variants let ``توقعات الطقس`` keep its natural wording without
    changing evidence-coverage semantics.
    """
    stem = stem_token(word)
    variants = {stem}
    for suffix in _DISPLAY_STEM_SUFFIXES:
        if stem.endswith(suffix) and len(stem) - len(suffix) >= 3:
            variants.add(stem[: -len(suffix)])
    return variants


def _clean_display_words(question: str, terms: QuestionTerms) -> list[str]:
    """Return original display words that carry the question's subject."""
    allowed = set(terms.entity_terms) | set(terms.claim_terms)
    words: list[str] = []
    seen: set[str] = set()
    for word in _WORD_RE.findall(question or ""):
        cleaned = re.sub(r"[\u060C\u061B\u061F\u066A-\u066D\u06D4]", "", word).strip(
            "؟?،,.:;!«»\"'()[]{}"
        )
        stem = stem_token(cleaned)
        if not cleaned or not (_display_stems(cleaned) & allowed) or stem in seen:
            continue
        seen.add(stem)
        words.append(cleaned)
    return words


def _detect_governorate(question: str) -> str:
    """Return the canonical governorate named as news subject, if any.

    A location used only as an institutional address (``سفارة فلسطين بالقاهرة``)
    is not a news filter and must not turn every generated query into a Cairo
    query.
    """
    normalized = normalize_text(question)
    if not normalized:
        return ""
    try:
        institutional = institutional_governorates(normalized)
    except Exception:
        institutional = set()
    for governorate in sorted(EGYPT_GOVERNORATES, key=len, reverse=True):
        if governorate in institutional:
            continue
        gov_norm = normalize_text(governorate)
        bare = re.sub(r"^ال", "", gov_norm)
        pattern = rf"(?<![\w])(?:[وفبلك])?(?:ال)?{re.escape(bare)}(?![\w])"
        if re.search(pattern, normalized):
            return governorate
    return ""


def _is_fuel_price_question(question: str) -> bool:
    normalized = normalize_text(question)
    return (
        any(term in normalized for term in _FUEL_TERMS)
        and any(term in normalized for term in _PRICE_TERMS)
    )


def _topic_phrase(
    question: str,
    terms: QuestionTerms,
    *,
    location: str,
    domain: str | None,
) -> str:
    words = _clean_display_words(question, terms)
    location_stem = stem_token(location) if location else ""
    domain_terms = set()
    if domain:
        from src.arabic_query import NEWS_DOMAIN_KEYWORDS

        domain_terms = set(NEWS_DOMAIN_KEYWORDS.get(domain, ()))
    kept: list[str] = []
    for word in words:
        norm = normalize_text(word)
        stem = stem_token(word)
        if norm in _LOCATION_FILLER_WORDS or stem in _LOCATION_FILLER_WORDS:
            continue
        if norm in _EGYPT_COUNTRY_WORDS or stem in _EGYPT_COUNTRY_WORDS:
            continue
        if location_stem and (stem == location_stem or norm == normalize_text(location)):
            continue
        if domain and (norm in domain_terms or stem in domain_terms):
            continue
        kept.append(word)
    return " ".join(kept[:8]).strip()


def build_discovery_query_plan(
    question: str,
    *,
    terms: QuestionTerms | None = None,
    max_queries: int = 2,
) -> list[DiscoveryQuery]:
    """Build a bounded, explainable set of YouTube queries for one question.

    The plan uses the user's actual topic and governorate, then adds at most one
    or two formal Arabic news variants. It deliberately does not append ``مصر``
    to every query: a query earns Egypt wording only when the question itself is
    Egypt-focused or its subject is an Egyptian sector/institution.
    """
    if terms is None or (not terms.entity_terms and not terms.claim_terms):
        terms = extract_question_terms(question)

    raw_question = re.sub(r"\s+", " ", str(question or "")).strip(" ؟?!.،,;:")
    normalized = normalize_text(question)
    location = _detect_governorate(question)
    domain = classify_news_domain(question)
    topic = _topic_phrase(question, terms, location=location, domain=domain)
    egypt_focus = (
        "مصر" in normalized
        or "مصري" in normalized
        or "المصريه" in normalized
        or bool(location)
    )
    plan: list[DiscoveryQuery] = []

    def add(query: str, reason: str) -> None:
        cleaned = re.sub(r"\s+", " ", query or "").strip(" ؟?!.،,;:")
        if cleaned:
            plan.append(DiscoveryQuery(query=cleaned, reason=reason))

    if is_gold_price_question(question):
        add("أسعار الذهب اليوم في مصر عيار 21", "gold_price")
        add("سعر الذهب اليوم في مصر", "gold_price")
        return _finalize_query_plan(plan, max_queries=max_queries)

    # A recognized historical event must be searched by its full name. Reducing
    # "ثورة 25 يناير" to "الثورة" returns unrelated revolutions such as the
    # Orabi revolt, whose transcript then cannot answer the question.
    if historical_event_anchor(question):
        add(raw_question, "historical_event_name")

    if _is_fuel_price_question(question):
        add("أسعار البنزين والسولار في مصر", "fuel_price_egypt")
        add("أسعار الوقود الجديدة مصر", "fuel_price_update")
        add("أسعار البنزين اليوم مصر", "fuel_price_today")
        add("قرارات وزارة البترول المصرية بشأن أسعار الوقود", "fuel_price_policy")
        return _finalize_query_plan(plan, max_queries=max_queries)

    if "طقس" in normalized or "الجو" in normalized:
        if location:
            add(f"حالة الطقس في {location} اليوم", "weather_governorate_today")
            add(f"توقعات الطقس في {location}", "weather_governorate_forecast")
        else:
            add("حالة الطقس في مصر اليوم", "weather_egypt_today")
            add("توقعات الطقس في مصر", "weather_egypt_forecast")
            add("الطقس في مصر اليوم", "weather_egypt")
        return _finalize_query_plan(plan, max_queries=max_queries)

    if domain == "health":
        if location:
            add(f"أخبار الصحة في {location}", "health_governorate")
            add(f"مديرية الصحة في {location}", "health_directorate")
            add(f"مستشفيات {location}", "health_hospitals")
            add(f"القوافل الطبية في {location}", "health_convoys")
        else:
            add("أخبار الصحة في مصر", "health_egypt")
            add("وزارة الصحة المصرية آخر الأخبار", "health_ministry")
            add("مستشفيات مصر", "health_hospitals")
    elif domain == "economy":
        if location:
            add(f"أخبار الاقتصاد في {location}", "economy_governorate")
            add(f"الاقتصاد في {location} اليوم", "economy_governorate_today")
        else:
            add("آخر أخبار الاقتصاد المصري", "economy_egypt")
            add("أخبار الاقتصاد في مصر اليوم", "economy_egypt_today")
            add("قرارات الحكومة المصرية الاقتصادية", "economy_policy")
            add("تطورات السوق المصري", "economy_market")
    elif domain == "sports":
        if location:
            add(f"أخبار الرياضة في {location}", "sports_governorate")
            add(f"الرياضة في {location} اليوم", "sports_governorate_today")
        else:
            add("آخر أخبار الرياضة في مصر", "sports_egypt")
            add("أخبار الرياضة المصرية اليوم", "sports_egypt_today")
    elif domain == "politics":
        if location:
            add(f"آخر أخبار {location}", "politics_governorate")
            add(f"أخبار {location} اليوم", "politics_governorate_today")
        else:
            add("آخر أخبار السياسة في مصر", "politics_egypt")
            add("أخبار الحكومة المصرية", "politics_government")
    elif domain == "society":
        if any(kw in normalized for kw in ("تعليم", "مدارس", "مدرسه", "جامعات", "جامعه", "education")):
            if location:
                add(f"أخبار التعليم في {location}", "education_governorate")
            else:
                add("أخبار التعليم في مصر", "education_egypt")
                add("مشاكل وقضايا التعليم المصري", "education_issues")
        elif location:
            add(f"أخبار المجتمع في {location}", "society_governorate")
        else:
            add("أخبار المجتمع المصري", "society_egypt")

    # "ما آخر أخبار محافظة المنوفية؟" has no news domain and no topic beyond the
    # governorate itself. Search the governorate's news directly instead of
    # falling back to the filler-heavy original question.
    if location and not domain and not topic:
        add(f"آخر أخبار {location}", "location_news")
        add(f"أخبار {location} اليوم", "location_news_today")
        add(f"أخبار محافظة {location}", "location_news_variant")

    _, media_subintent, channel = detect_resource_intent(question)
    if channel and topic:
        add(f"{channel} {topic}", "channel_topic")
    elif channel and domain:
        domain_ar = {
            "economy": "الاقتصاد المصري",
            "health": "الصحة في مصر",
            "education": "التعليم في مصر",
            "politics": "السياسة المصرية",
            "sports": "الرياضة المصرية",
            "society": "المجتمع المصري",
        }.get(domain, "")
        if domain_ar:
            add(f"{channel} {domain_ar}", "channel_domain")

    if topic:
        if media_subintent == "explanation":
            add(f"شرح {topic}", "topic_explanation")
        elif media_subintent == "interview":
            add(f"لقاء {topic}", "topic_interview")
        if location:
            add(f"آخر أخبار {topic} في {location}", "topic_location")
            add(f"{topic} {location}", "topic_location_exact")
        else:
            add(topic, "topic_terms")
            if egypt_focus or domain:
                add(f"آخر أخبار {topic} في مصر", "topic_egypt")
            add(f"{topic} آخر الأخبار", "topic_latest")

    if not plan and raw_question:
        clean_fallback = strip_conversational_framing(raw_question) or raw_question
        add(clean_fallback, "original_question")

    return _finalize_query_plan(plan, max_queries=max_queries)


def _finalize_query_plan(
    plan: Sequence[DiscoveryQuery], *, max_queries: int
) -> list[DiscoveryQuery]:
    unique: list[DiscoveryQuery] = []
    seen: set[str] = set()
    for item in plan:
        key = normalize_text(item.query)
        if not item.query or key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= max(1, int(max_queries)):
            break
    return unique


def build_discovery_queries(
    question: str,
    *,
    terms: QuestionTerms | None = None,
    max_queries: int = 2,
) -> list[str]:
    """Backward-compatible list view of :func:`build_discovery_query_plan`."""
    return [
        item.query
        for item in build_discovery_query_plan(
            question, terms=terms, max_queries=max_queries
        )
    ]


def describe_discovery_queries(
    question: str,
    *,
    terms: QuestionTerms | None = None,
    max_queries: int = 2,
) -> dict[str, Any]:
    """Return the safe, structured keyword diagnostics used by the CLI and trace."""
    resolved_terms = terms or extract_question_terms(question)
    plan = build_discovery_query_plan(
        question, terms=resolved_terms, max_queries=max_queries
    )
    location = _detect_governorate(question)
    domain = classify_news_domain(question)
    return {
        "original_question": str(question or ""),
        "normalized_question": normalize_text(question),
        "domain": domain,
        "location": location,
        "topic": _topic_phrase(
            question,
            resolved_terms,
            location=location,
            domain=domain,
        ),
        "entities": list(resolved_terms.entity_terms),
        "claim_terms": list(resolved_terms.claim_terms),
        "location_terms": list(resolved_terms.location_terms),
        "queries": [
            {"query": item.query, "reason": item.reason} for item in plan
        ],
        "query_count": len(plan),
    }


def _candidate_from_api(video: Mapping[str, Any], query: str) -> VideoCandidate | None:
    video_id = str(video.get("video_id") or "").strip()
    if not video_id:
        return None
    return VideoCandidate(
        video_id=video_id,
        title=str(video.get("video_title") or video.get("title") or "").strip(),
        description=str(video.get("description") or "").strip(),
        channel_id=str(video.get("channel_id") or "").strip(),
        channel_title=str(video.get("channel_title") or "").strip(),
        published_at=str(video.get("published_at") or "").strip(),
        original_url=str(video.get("original_url") or f"https://www.youtube.com/watch?v={video_id}"),
        query=query,
        discovery_source="youtube_data_api",
    )


def _candidate_from_metadata(video: Mapping[str, Any]) -> VideoCandidate | None:
    video_id = str(video.get("video_id") or "").strip()
    if not video_id:
        return None
    return VideoCandidate(
        video_id=video_id,
        title=str(video.get("title") or "").strip(),
        channel_title=str(video.get("channel_title") or "").strip(),
        published_at=str(video.get("published_at") or "").strip(),
        original_url=str(video.get("url") or f"https://www.youtube.com/watch?v={video_id}"),
        discovery_source="metadata_cache",
    )


def discover_candidates(
    question: str,
    *,
    config: OnDemandDiscoveryConfig,
    terms: QuestionTerms | None = None,
    client: Any | None = None,
    cache_dir: Any | None = None,
    now: datetime | None = None,
    trace_id: str | None = None,
    published_after: str | None = None,
    published_before: str | None = None,
) -> DiscoveryBatch:
    """Search YouTube for candidates, with an in-memory TTL cache and metadata fallback.

    ``published_after``/``published_before`` are UTC RFC3339 bounds resolved by
    :mod:`src.date_window`. When omitted, the configured freshness window is
    used for backwards compatibility.
    """
    terms = terms or extract_question_terms(question)
    query_plan = build_discovery_query_plan(
        question, terms=terms, max_queries=config.max_queries
    )
    queries = [item.query for item in query_plan]
    plan_payload = [
        {"query": item.query, "reason": item.reason} for item in query_plan
    ]
    batch = DiscoveryBatch(queries=queries, query_plan=plan_payload)
    trace_log(
        trace_id,
        "youtube_discovery_queries",
        queries=queries,
        query_plan=plan_payload,
        max_queries=config.max_queries,
        max_results_per_query=config.max_results_per_query,
        max_candidates=config.max_candidates,
    )
    if not queries:
        batch.errors.append("no_discovery_query")
        trace_log(trace_id, "youtube_discovery_result", api_used=False, candidates=0, errors=batch.errors)
        return batch

    current = now or _now()
    if published_after is None:
        # Round to the hour so repeated queries within the cache TTL hit _SEARCH_CACHE
        # instead of missing on microsecond precision and burning YouTube API quota.
        rounded_after = (current - timedelta(days=max(1, config.freshness_days))).replace(
            minute=0, second=0, microsecond=0
        )
        published_after = rounded_after.isoformat().replace("+00:00", "Z")
    trace_log(
        trace_id,
        "youtube_discovery_window",
        published_after=published_after,
        published_before=published_before,
    )

    api_client = client
    if api_client is None:
        try:
            api_client = YouTubeDataAPIClient.from_local_config()
            api_client.timeout = config.api_timeout_seconds
            api_client.retries = config.api_retries
        except (YouTubeConfigurationError, OSError, ValueError) as exc:
            batch.errors.append(f"youtube_api_unavailable: {type(exc).__name__}")
            trace_log(trace_id, "youtube_api_unavailable", error_type=type(exc).__name__)
            api_client = None

    def _cache_bucket(ts: str | None) -> str | None:
        if not ts:
            return None
        return str(ts)[:13]

    seen: set[str] = set()
    for query in queries:
        cache_key = (
            query,
            config.max_results_per_query,
            _cache_bucket(published_after),
            _cache_bucket(published_before),
        )
        cached = _cache_get(cache_key)
        if cached is not None:
            batch.cache_hits += 1
            result = cached
            trace_log(trace_id, "youtube_api_cache_hit", query=query)
        elif api_client is None:
            continue
        else:
            try:
                result = search_videos_for_source_leads(
                    api_client,
                    query,
                    max_results=config.max_results_per_query,
                    published_after=published_after,
                    published_before=published_before,
                )
                batch.api_used = True
                trace_log(
                    trace_id,
                    "youtube_api_request",
                    query=query,
                    outcome="ok",
                    videos=len(result.get("videos") or []),
                )
                _cache_set(cache_key, result, config.cache_ttl_minutes * 60)
                try:
                    if cache_dir is not None:
                        write_api_discovery_cache(result, cache_dir)
                    else:
                        write_api_discovery_cache(result)
                except OSError:
                    logger.warning("Could not write YouTube discovery cache", exc_info=True)
            except (YouTubeApiError, OSError, ValueError) as exc:
                batch.errors.append(f"{query}: {type(exc).__name__}: {exc}")
                trace_log(
                    trace_id,
                    "youtube_api_request",
                    query=query,
                    outcome="error",
                    error_type=type(exc).__name__,
                    error=str(exc)[:200],
                )
                continue
        for video in result.get("videos") or []:
            candidate = _candidate_from_api(video, query)
            if candidate is None or candidate.video_id in seen:
                continue
            seen.add(candidate.video_id)
            batch.candidates.append(candidate)

    if config.metadata_cache_fallback:
        after_dt = _parse_datetime(published_after) if published_after else None
        before_dt = _parse_datetime(published_before) if published_before else None
        for video in search_cached_youtube_metadata(question, limit=config.max_candidates):
            candidate = _candidate_from_metadata(video)
            if candidate is None or candidate.video_id in seen:
                continue
            cand_dt = _parse_datetime(candidate.published_at)
            if cand_dt is not None:
                if after_dt is not None and cand_dt < after_dt:
                    continue
                if before_dt is not None and cand_dt > before_dt:
                    continue
            seen.add(candidate.video_id)
            batch.candidates.append(candidate)

    trace_log(
        trace_id,
        "youtube_discovery_result",
        api_used=batch.api_used,
        cache_hits=batch.cache_hits,
        candidates=len(batch.candidates),
        errors=batch.errors,
    )
    return batch


def _cosine(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _channel_reliability(
    channel_ids: Iterable[str],
    *,
    db_config: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    ids = [channel_id for channel_id in dict.fromkeys(channel_ids) if channel_id]
    scores = {channel_id: 0.5 for channel_id in ids}
    if not ids:
        return scores
    try:
        with psycopg2.connect(**dict(db_config or get_db_config()), cursor_factory=RealDictCursor,
                              connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT channel_id, verification_status, egypt_relevance_score,
                              ranking_score
                       FROM youtube_channel_registry WHERE channel_id = ANY(%s)""",
                    (ids,),
                )
                rows = cur.fetchall()
    except Exception:
        logger.info("Channel reliability lookup unavailable", exc_info=True)
        return scores
    for row in rows:
        channel_id = str(row.get("channel_id") or "")
        if not channel_id:
            continue
        score = 0.9 if row.get("verification_status") == "identity_verified" else 0.65
        relevance = row.get("egypt_relevance_score")
        try:
            if relevance is not None:
                score = (score + max(0.0, min(1.0, float(relevance)))) / 2
        except (TypeError, ValueError):
            pass
        scores[channel_id] = score
    return scores


def _freshness_score(published_at: str, *, now: datetime, freshness_days: int) -> float:
    published = _parse_datetime(published_at)
    if published is None:
        return 0.35
    age_days = max(0.0, (now - published).total_seconds() / 86400.0)
    return max(0.0, min(1.0, 1.0 - age_days / max(1, freshness_days)))


def _language_score(title: str, description: str) -> float:
    text = f"{title} {description}"
    if re.search(r"[\u0600-\u06FF]", text):
        return 1.0
    if re.search(r"[A-Za-z]", text):
        return 0.65
    return 0.5


_GOLD_SUBJECT_TERMS = ("ذهب", "دهب", "عيار", "جرام", "صاغه", "صاغة")
_GOLD_PRICE_TERMS = ("سعر", "اسعار", "بكام", "جنيه", "تحديث", "سجل", "سعر اليوم")
_GOLD_REPORTING_TERMS = (
    "اخبار", "نشره", "تقرير", "مباشر", "اقتصاد", "بورصه", "تداول",
    "بيزنس", "مال", "تحليل", "تغطيه",
)
_GOLD_EGYPT_TERMS = (
    "مصر", "مصري", "المصري", "القاهره", "جنيه", "egp", "البنك", "الصاغه",
    "الصاغة",
)
_GOLD_VLOG_TERMS = (
    "اشتريت", "اشتري", "جبت", "رحت", "نفسي", "مستعمل", "بتاعي", "دهبي",
    "هديه", "هدية", "تجربتي", "يوميات", "vlog", "قناتي", "فلوق", "شوبنج",
)


def _gold_reporting_signal(
    candidate: VideoCandidate,
    *,
    reliability: float,
) -> tuple[float, float, bool]:
    """Score explicit Egyptian gold-price reporting from metadata only.

    Title keywords alone are not enough: a personal "I bought gold" vlog can
    contain ``ذهب`` and still carry no price report. The signal therefore
    requires a gold subject *and* a price cue, prefers title hits, penalises
    first-person shopping language, and records Egypt/EGP relevance.
    """
    title = normalize_text(candidate.title)
    description = normalize_text(candidate.description)
    channel = normalize_text(candidate.channel_title)
    combined = f"{title} {description}"

    def _has(text: str, terms: tuple[str, ...]) -> bool:
        return any(term in text for term in terms)

    title_gold = _has(title, _GOLD_SUBJECT_TERMS)
    title_price = _has(title, _GOLD_PRICE_TERMS)
    description_gold = _has(description, _GOLD_SUBJECT_TERMS)
    description_price = _has(description, _GOLD_PRICE_TERMS)
    combined_gold = _has(combined, _GOLD_SUBJECT_TERMS)

    score = 0.0
    if title_gold and title_price:
        score += 0.60
    elif title_gold:
        # A gold-themed title without a price cue is weak evidence of a price
        # report, even if it is lexically similar to the question.
        score += 0.20
    if description_gold and description_price:
        score += 0.25
    elif description_gold:
        score += 0.08
    if title_gold and re.search(r"عيار\s*\d{1,2}", title):
        score += 0.10
    if _has(title, _GOLD_REPORTING_TERMS):
        score += 0.05
    if _has(combined, _GOLD_EGYPT_TERMS):
        score += 0.05
    vlog = _has(combined, _GOLD_VLOG_TERMS)
    if vlog:
        score -= 0.45
    elif re.search(r"\b(?:انا|أنا)\b", title) and title_gold:
        # First-person framing is usually a personal experience rather than a
        # market report.
        score -= 0.15
    score = max(0.0, min(1.0, score))

    egypt_score = 1.0 if _has(description, _GOLD_EGYPT_TERMS) or _has(
        title, _GOLD_EGYPT_TERMS
    ) else 0.0
    if not egypt_score and (
        reliability >= 0.65 or "مصر" in channel or "egypt" in channel
    ):
        egypt_score = 0.65
    elif not egypt_score:
        egypt_score = 0.2
    return round(score, 4), round(egypt_score, 4), vlog


def rank_candidates(
    question: str,
    candidates: Sequence[VideoCandidate],
    *,
    config: OnDemandDiscoveryConfig,
    terms: QuestionTerms | None = None,
    embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    db_config: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> list[VideoCandidate]:
    """Rank candidates with semantic, lexical, reliability, freshness and language signals."""
    terms = terms or extract_question_terms(question)
    current = now or _now()
    reliability = _channel_reliability(
        (candidate.channel_id for candidate in candidates),
        db_config=db_config,
    )

    semantic_scores: list[float] = [0.0] * len(candidates)
    if embedder is not None and candidates:
        try:
            vectors = list(embedder([question, *[candidate.text for candidate in candidates]]))
            if len(vectors) == len(candidates) + 1:
                query_vector = vectors[0]
                semantic_scores = [
                    _cosine(query_vector, vector) for vector in vectors[1:]
                ]
        except Exception:
            logger.info("Semantic candidate ranking unavailable; using lexical ranking", exc_info=True)

    normalized_question = normalize_text(question)
    gold_question = is_gold_price_question(question)
    requested_channel = detect_channel_or_publisher(question)
    requested_channel_norm = normalize_text(requested_channel) if requested_channel else ""
    for index, candidate in enumerate(candidates):
        coverage = term_coverage(candidate.text, terms)
        lexical = coverage.overall
        if normalized_question and normalized_question in normalize_text(candidate.text):
            lexical = min(1.0, lexical + 0.1)
        candidate.lexical_score = round(lexical, 4)
        candidate.semantic_score = round(semantic_scores[index], 4)
        candidate.reliability_score = round(reliability.get(candidate.channel_id, 0.5), 4)
        candidate.freshness_score = round(
            _freshness_score(candidate.published_at, now=current, freshness_days=config.freshness_days),
            4,
        )
        candidate.language_score = _language_score(candidate.title, candidate.description)
        candidate.gold_question = gold_question
        if gold_question:
            (
                candidate.gold_reporting_score,
                candidate.gold_egypt_score,
                candidate.gold_vlog_penalty,
            ) = _gold_reporting_signal(
                candidate,
                reliability=candidate.reliability_score,
            )
        if gold_question:
            # A price question needs an explicit price report, not merely a
            # semantically similar gold-themed video. Vlog-style first-person
            # shopping content is demoted even when it mentions gold.
            candidate.final_score = (
                candidate.semantic_score * 0.28
                + candidate.lexical_score * 0.18
                + candidate.gold_reporting_score * 0.26
                + candidate.reliability_score * 0.11
                + candidate.freshness_score * 0.09
                + candidate.gold_egypt_score * 0.08
            )
            if candidate.gold_vlog_penalty:
                candidate.final_score *= 0.55
        elif embedder is not None:
            candidate.final_score = (
                candidate.semantic_score * 0.40
                + candidate.lexical_score * 0.35
                + candidate.reliability_score * 0.10
                + candidate.freshness_score * 0.10
                + candidate.language_score * 0.05
            )
        else:
            candidate.final_score = (
                candidate.lexical_score * 0.60
                + candidate.reliability_score * 0.15
                + candidate.freshness_score * 0.20
                + candidate.language_score * 0.05
            )
        # Demote borderline sensational/clickbait titles from unverified channels
        # so verified/objective news channels outrank them even below hard-reject.
        clickbait_risk = youtube_clickbait_risk_score(
            title=candidate.title,
            channel=candidate.channel_title,
            text=candidate.description,
        )
        if clickbait_risk >= 0.25 and candidate.reliability_score < 0.65:
            candidate.final_score *= max(0.35, 1.0 - 0.5 * clickbait_risk)
        if requested_channel_norm:
            cand_channel_norm = normalize_text(candidate.channel_title)
            if requested_channel_norm in cand_channel_norm or requested_channel_norm in normalize_text(candidate.title):
                candidate.final_score += 0.25
            elif cand_channel_norm:
                candidate.final_score *= 0.65
        candidate.final_score = round(candidate.final_score, 4)

    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.final_score,
            candidate.published_at or "",
            candidate.video_id,
        ),
        reverse=True,
    )


def _is_gaming_non_news_candidate(candidate: VideoCandidate, question: str = "") -> bool:
    """True when a YouTube candidate is a video-game clip unrelated to a news query."""
    return is_gaming_non_news_youtube_text(
        title=candidate.title,
        channel=candidate.channel_title,
        text=candidate.description,
        question=question,
    )


def select_candidates(
    ranked: Sequence[VideoCandidate],
    *,
    config: OnDemandDiscoveryConfig,
    db_config: Mapping[str, Any] | None = None,
    now: datetime | None = None,
    question: str = "",
) -> dict[str, Any]:
    """Apply relevance, reuse, cooldown and acquisition limits."""
    states = get_video_knowledge_states(
        [candidate.video_id for candidate in ranked],
        db_config=db_config,
        cooldown_hours=config.cooldown_hours,
        backoff_hours=config.retry_backoff_hours,
        max_backoff_hours=config.max_retry_backoff_hours,
        now=now,
    )
    qualified: list[VideoCandidate] = []
    skipped: list[dict[str, Any]] = []
    for candidate in ranked:
        state = states.get(candidate.video_id) or {}
        retry = state.get("retry") or {}
        candidate.already_indexed = bool(state.get("already_indexed"))
        candidate.acquisition_status = state.get("acquisition_status")
        candidate.retry_allowed = bool(retry.get("allowed", True))
        candidate.retry_reason = str(retry.get("reason") or "unknown")
        candidate.next_retry_at = retry.get("next_retry_at")
        if is_sensational_tabloid_youtube_text(
            title=candidate.title,
            channel=candidate.channel_title,
            text=candidate.description,
        ):
            skipped.append({
                "video_id": candidate.video_id,
                "reason": "sensational_tabloid_clickbait",
            })
            continue
        if _is_gaming_non_news_candidate(candidate, question=question):
            skipped.append({
                "video_id": candidate.video_id,
                "reason": "gaming_entertainment_non_news",
            })
            continue
        if (
            candidate.gold_question
            and not candidate.already_indexed
            and candidate.gold_reporting_score < 0.30
        ):
            skipped.append({
                "video_id": candidate.video_id,
                "reason": "not_gold_price_report",
                "gold_reporting_score": candidate.gold_reporting_score,
            })
            continue
        if candidate.final_score < config.min_relevance:
            skipped.append({
                "video_id": candidate.video_id,
                "reason": "below_min_relevance",
                "final_score": candidate.final_score,
            })
            continue
        if not candidate.already_indexed and not candidate.retry_allowed:
            skipped.append({
                "video_id": candidate.video_id,
                "reason": candidate.retry_reason,
                "next_retry_at": candidate.next_retry_at,
            })
            continue
        qualified.append(candidate)

    selected: list[VideoCandidate] = []
    for candidate in qualified:
        if candidate.already_indexed:
            selected.append(candidate)
            if len(selected) >= config.max_candidates:
                break
    acquisitions_left = config.max_acquisitions
    for candidate in qualified:
        if candidate.already_indexed or acquisitions_left <= 0:
            continue
        selected.append(candidate)
        acquisitions_left -= 1
        if len(selected) >= config.max_candidates:
            break

    selected_ids = {candidate.video_id for candidate in selected}
    for candidate in qualified:
        if candidate.video_id not in selected_ids:
            skipped.append({
                "video_id": candidate.video_id,
                "reason": "max_acquisitions",
                "final_score": candidate.final_score,
            })

    return {
        "selected": selected,
        "skipped": skipped,
        "states": states,
    }


def _default_acquirer(candidate: VideoCandidate, *, config: OnDemandDiscoveryConfig,
                      db_config: Mapping[str, Any] | None, embedder: Any | None) -> dict[str, Any]:
    from src.youtube_public_transcript import YouTubeAudioDownloader

    downloader = YouTubeAudioDownloader(
        max_duration_seconds=1800,
        max_filesize_mb=100,
    )
    return run_public_acquisition(
        candidate.video_id,
        db_config=db_config,
        metadata_resolver=lambda _video_id: candidate.metadata(),
        audio_downloader=downloader,
        allow_cohere=config.allow_cohere,
        max_retries=config.acquisition_max_retries,
        keep_audio=False,
        embedder=embedder,
        persist=True,
        reuse_existing=True,
    )


def discover_and_acquire(
    question: str,
    *,
    config: OnDemandDiscoveryConfig,
    terms: QuestionTerms | None = None,
    client: Any | None = None,
    embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    db_config: Mapping[str, Any] | None = None,
    cache_dir: Any | None = None,
    acquirer: Callable[[VideoCandidate], Mapping[str, Any]] | None = None,
    now: datetime | None = None,
    trace_id: str | None = None,
    published_after: str | None = None,
    published_before: str | None = None,
) -> dict[str, Any]:
    """Discover, rank, select, reuse or acquire, and report metadata-only suggestions."""
    terms = terms or extract_question_terms(question)
    trace_log(
        trace_id,
        "discovery_start",
        enabled=bool(config.enabled),
        max_queries=config.max_queries,
        max_candidates=config.max_candidates,
        max_acquisitions=config.max_acquisitions,
        allow_cohere=config.allow_cohere,
    )
    result: dict[str, Any] = {
        "used": False,
        "enabled": config.enabled,
        "api_used": False,
        "queries": [],
        "candidates": 0,
        "selected": [],
        "acquired": [],
        "reused": [],
        "skipped": [],
        "errors": [],
        "suggestions": [],
        "evidence_after_discovery": False,
    }
    if not config.enabled:
        result["reason"] = "disabled"
        return result

    batch = discover_candidates(
        question,
        config=config,
        terms=terms,
        client=client,
        cache_dir=cache_dir,
        now=now,
        trace_id=trace_id,
        published_after=published_after,
        published_before=published_before,
    )
    result.update({
        "used": bool(batch.queries),
        "api_used": batch.api_used,
        "queries": batch.queries,
        "errors": batch.errors,
        "cache_hits": batch.cache_hits,
    })
    if not batch.candidates:
        result["reason"] = "no_candidates"
        return result

    ranked = rank_candidates(
        question,
        batch.candidates,
        config=config,
        terms=terms,
        embedder=embedder,
        db_config=db_config,
        now=now,
    )[:config.max_candidates]
    result["candidates"] = len(ranked)
    selection = select_candidates(ranked, config=config, db_config=db_config, now=now, question=question)
    result["selected"] = [candidate.video_id for candidate in selection["selected"]]
    result["skipped"] = selection["skipped"]
    trace_log(
        trace_id,
        "discovery_ranking",
        candidates=len(ranked),
        top=[
            {
                "video_id": candidate.video_id,
                "final_score": candidate.final_score,
                "lexical_score": candidate.lexical_score,
                "semantic_score": candidate.semantic_score,
                "already_indexed": candidate.already_indexed,
            }
            for candidate in ranked[:5]
        ],
        selected=result["selected"],
        skipped=selection["skipped"],
    )

    acquired_count = 0
    for candidate in selection["selected"]:
        if candidate.already_indexed:
            state = selection["states"].get(candidate.video_id) or {}
            reused = {
                "video_id": candidate.video_id,
                "status": "indexed",
                "status_reason": "reused_active_transcript",
                "reused": True,
                "rag_available": True,
                "transcript_id": state.get("transcript_id"),
                "source_document_id": state.get("source_document_id"),
                "article_id": state.get("article_id"),
                "title": candidate.title,
                "channel_title": candidate.channel_title,
                "url": candidate.original_url or f"https://www.youtube.com/watch?v={candidate.video_id}",
                "published_at": candidate.published_at,
                "language": state.get("language") or "",
                "provenance": state.get("provenance") or "",
                "timestamps_available": bool(state.get("timestamps_available")),
                "segment_count": state.get("segment_count"),
                "chunks_indexed": state.get("active_chunk_count"),
                "embedded_chunks": state.get("embedded_chunk_count"),
                "error": "",
            }
            trace_log(
                trace_id,
                "acquisition_result",
                video_id=candidate.video_id,
                status="indexed",
                reused=True,
                rag_available=True,
            )
            result["reused"].append(reused)
            result["acquired"].append(reused)
            continue
        if acquired_count >= config.max_acquisitions:
            continue
        acquired_count += 1
        trace_log(
            trace_id,
            "acquisition_start",
            video_id=candidate.video_id,
            title=candidate.title[:120],
            already_indexed=bool(candidate.already_indexed),
        )
        try:
            if acquirer is not None:
                raw = dict(acquirer(candidate))
            else:
                raw = _default_acquirer(
                    candidate,
                    config=config,
                    db_config=db_config,
                    embedder=embedder,
                )
        except Exception as exc:
            logger.exception("On-demand acquisition failed for video_id=%s", candidate.video_id)
            raw = {
                "video_id": candidate.video_id,
                "status": "rejected",
                "status_reason": f"acquisition_exception: {type(exc).__name__}: {exc}",
                "reused": False,
                "rag_available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        entry = {
            "video_id": candidate.video_id,
            "status": raw.get("status") or "unknown",
            "status_reason": raw.get("status_reason") or raw.get("error") or "",
            "status_label_ar": raw.get("status_label_ar") or "",
            "reused": bool(raw.get("reused")),
            "rag_available": bool(raw.get("rag_available")),
            "transcript_id": raw.get("transcript_id"),
            "source_document_id": raw.get("source_document_id"),
            "article_id": raw.get("article_id"),
            "title": candidate.title,
            "channel_title": candidate.channel_title,
            "url": candidate.original_url or f"https://www.youtube.com/watch?v={candidate.video_id}",
            "published_at": candidate.published_at,
            "language": raw.get("language") or "",
            "provenance": raw.get("provenance") or "",
            "acquisition_method": raw.get("method") or "",
            "timestamps_available": bool(raw.get("timestamps_available")),
            "segment_count": raw.get("segment_count"),
            "chunks_indexed": raw.get("chunks_indexed"),
            "embedded_chunks": raw.get("embedded_chunks"),
            "error": raw.get("error") or "",
        }
        trace_log(
            trace_id,
            "acquisition_result",
            video_id=candidate.video_id,
            status=entry["status"],
            status_reason=entry["status_reason"],
            reused=entry["reused"],
            rag_available=entry["rag_available"],
            transcript_id=entry["transcript_id"],
            segment_count=entry["segment_count"],
            chunks_indexed=entry["chunks_indexed"],
            embedded_chunks=entry["embedded_chunks"],
            error=entry["error"],
        )
        result["acquired"].append(entry)

    selected_ids = {candidate.video_id for candidate in selection["selected"]}
    suggestions: list[dict[str, Any]] = []
    for candidate in ranked:
        if len(suggestions) >= config.max_suggestions:
            break
        if candidate.video_id in selected_ids:
            continue
        if candidate.final_score < config.min_relevance:
            continue
        suggestion = candidate.as_dict()
        suggestion["reason"] = "metadata_only"
        suggestion["acquisition_status"] = candidate.acquisition_status
        suggestion["analysis_status"] = "not_acquired"
        suggestions.append(suggestion)
    result["suggestions"] = suggestions

    # One ordered view for the UI. Selected videos carry their real acquisition
    # outcome; non-selected candidates remain explicitly metadata-only.
    by_id = {
        str(entry.get("video_id")): {
            **entry,
            "metadata_only": not bool(entry.get("rag_available")),
            "analysis_status": "indexed" if entry.get("rag_available") else str(entry.get("status") or "failed"),
        }
        for entry in result["acquired"]
    }
    for suggestion in suggestions:
        by_id.setdefault(str(suggestion.get("video_id")), suggestion)
    result["videos"] = [
        by_id[candidate.video_id]
        for candidate in ranked
        if candidate.video_id in by_id
    ]
    result["reason"] = "discovery_completed"
    trace_log(
        trace_id,
        "discovery_complete",
        used=bool(result.get("used")),
        api_used=bool(result.get("api_used")),
        candidates=result.get("candidates"),
        selected=result.get("selected"),
        acquired=[
            {
                "video_id": entry.get("video_id"),
                "status": entry.get("status"),
                "rag_available": entry.get("rag_available"),
            }
            for entry in result.get("acquired") or []
        ],
        suggestions=len(suggestions),
        errors=result.get("errors"),
    )
    return result


def should_attempt_discovery(
    *,
    config: OnDemandDiscoveryConfig,
    source_types: tuple[str, ...] | None,
    intent: str,
    terms: QuestionTerms,
) -> tuple[bool, str]:
    """Decide whether the bounded discovery loop may run for this request."""
    if not config.enabled:
        return False, "disabled"
    if source_types is not None and "youtube" not in source_types:
        return False, "source_filter"
    if intent not in {"news_search", "latest_news"}:
        return False, "intent"
    if terms.markers:
        return False, "explicit_marker"
    if not terms.has_specific_terms and intent != "latest_news":
        return False, "no_specific_terms"
    return True, "insufficient_evidence"


__all__ = [
    "DiscoveryBatch",
    "VideoCandidate",
    "build_discovery_queries",
    "clear_discovery_cache",
    "discover_and_acquire",
    "discover_candidates",
    "rank_candidates",
    "select_candidates",
    "should_attempt_discovery",
]
