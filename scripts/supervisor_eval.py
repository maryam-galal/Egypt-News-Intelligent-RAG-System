"""Supervisor evaluation suite for the Egypt News RAG application.

Runs live HTTP checks against a locally running API, verifies persisted state in
PostgreSQL, and writes a machine-readable JSON report plus a Markdown summary.

The suite is intentionally read-mostly. The only consent decision it performs
is a decline (which must never start discovery) and an approve lifecycle whose
stored request is deliberately restricted to newspaper sources, so approving it
cannot call YouTube or download media. End-to-end approval with real discovery
was verified separately in logs/consent_approve_final.txt.

Usage:
    py -3 scripts/supervisor_eval.py
    py -3 scripts/supervisor_eval.py --base-url http://127.0.0.1:8000
    py -3 scripts/supervisor_eval.py --only D04
"""
from __future__ import annotations

import argparse
import html
import json
import re
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import psycopg2
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.db_loader import get_db_config  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
OUT_DIR = ROOT / "logs"
STATE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------


@dataclass
class HttpResult:
    status: int
    body: Any
    text: str
    elapsed_ms: float
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def json(self) -> dict[str, Any]:
        return self.body if isinstance(self.body, dict) else {}


def api_request(
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 240.0,
    stream: bool = False,
) -> HttpResult | requests.Response:
    url = STATE["base_url"].rstrip("/") + path
    started = time.perf_counter()
    try:
        response = requests.request(
            method,
            url,
            json=json_body,
            headers=headers,
            timeout=timeout,
            stream=stream,
        )
    except requests.RequestException as exc:
        return HttpResult(0, {"error": f"{type(exc).__name__}: {exc}"}, str(exc), (time.perf_counter() - started) * 1000)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if stream:
        return response
    text = response.text
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    return HttpResult(response.status_code, body, text, elapsed_ms, dict(response.headers))


def create_conversation() -> HttpResult:
    return api_request("POST", "/api/rag/conversations")


def ask(
    question: str,
    *,
    conversation_id: str | None = None,
    request_id: str | None = None,
    timeout: float = 240.0,
    **overrides: Any,
) -> HttpResult:
    if conversation_id is None:
        created = create_conversation()
        if created.status != 201:
            return HttpResult(created.status, {"detail": "conversation_creation_failed", "body": created.body}, created.text, created.elapsed_ms)
        conversation_id = created.json().get("conversation_id")
    payload: dict[str, Any] = {
        "question": question,
        "conversation_id": conversation_id,
        "top_k": 3,
    }
    payload.update(overrides)
    if request_id:
        payload["request_id"] = request_id
    return api_request("POST", "/api/rag/ask", json_body=payload, timeout=timeout)


def stream_ask(question: str, *, timeout: float = 240.0, **overrides: Any) -> tuple[list[dict[str, Any]], int, float]:
    created = create_conversation()
    if created.status != 201:
        return [], created.status, created.elapsed_ms
    payload: dict[str, Any] = {
        "question": question,
        "conversation_id": created.json().get("conversation_id"),
        "top_k": 3,
    }
    payload.update(overrides)
    started = time.perf_counter()
    response = api_request("POST", "/api/rag/ask/stream", json_body=payload, timeout=timeout, stream=True)
    if isinstance(response, HttpResult):
        return [], response.status, response.elapsed_ms
    events: list[dict[str, Any]] = []
    try:
        response.encoding = "utf-8"
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data: "):
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                events.append(event)
                if event.get("type") == "done":
                    break
    finally:
        response.close()
    return events, response.status_code, (time.perf_counter() - started) * 1000


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------


def db_query(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    conn = psycopg2.connect(**get_db_config(), connect_timeout=10)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            rows = cur.fetchall()
        return [dict(zip(columns, row)) for row in rows]
    finally:
        conn.close()


def db_scalar(sql: str, params: tuple[Any, ...] = ()) -> Any:
    rows = db_query(sql, params)
    if not rows:
        return None
    return next(iter(rows[0].values()))


def discovery_snapshot() -> dict[str, int]:
    return {
        "runs": int(db_scalar("SELECT COUNT(*) FROM youtube_discovery_runs") or 0),
        "max_run_id": int(db_scalar("SELECT COALESCE(MAX(id), 0) FROM youtube_discovery_runs") or 0),
        "acquisitions": int(db_scalar("SELECT COUNT(*) FROM youtube_video_acquisitions") or 0),
    }


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------


class CaseContext:
    def __init__(self, case_id: str, group: str, description: str) -> None:
        self.case_id = case_id
        self.group = group
        self.description = description
        self.checks: list[dict[str, Any]] = []
        self.details: dict[str, Any] = {}

    def check(self, name: str, ok: Any, detail: Any = "") -> bool:
        passed = bool(ok)
        self.checks.append({"name": name, "ok": passed, "detail": str(detail)[:1200]})
        return passed

    def note(self, key: str, value: Any) -> None:
        self.details[key] = value

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(item["ok"] for item in self.checks)


def answer_text(body: dict[str, Any]) -> str:
    raw = str(body.get("answer") or "")
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", raw))).strip()


def normalize_digits(text: str) -> str:
    translation = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    return str(text).translate(translation).replace(",", "").replace("٬", "")


def contains_any(text: str, terms: list[str] | tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def source_summary(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary = []
    for source in sources or []:
        summary.append(
            {
                "type": source.get("source_type"),
                "id": source.get("source_id"),
                "title": str(source.get("title") or "")[:140],
                "published_at": source.get("published_at"),
                "start_ms": source.get("evidence_start_ms"),
                "end_ms": source.get("evidence_end_ms"),
                "timestamp_url": source.get("timestamp_url"),
                "cited": bool(source.get("cited_in_answer")),
                "provenance": source.get("transcript_provenance"),
            }
        )
    return summary


def record_response(ctx: CaseContext, result: HttpResult, *, include_sources: bool = True) -> dict[str, Any]:
    body = result.json()
    ctx.note("http_status", result.status)
    ctx.note("elapsed_ms", round(result.elapsed_ms, 2))
    if body:
        ctx.note("answer", answer_text(body)[:1600])
        ctx.note("approval_required", body.get("approval_required"))
        ctx.note("evidence_assessment", body.get("evidence_assessment"))
        ctx.note("date_window", body.get("date_window"))
        ctx.note("timings", body.get("timings"))
        ctx.note("discovery", {
            "used": (body.get("discovery") or {}).get("used"),
            "reason": (body.get("discovery") or {}).get("reason"),
            "api_used": (body.get("discovery") or {}).get("api_used"),
            "candidates": (body.get("discovery") or {}).get("candidates"),
            "acquired": len((body.get("discovery") or {}).get("acquired") or []),
        })
        if include_sources:
            ctx.note("sources", source_summary(body.get("sources") or []))
    return body


def assert_http_ok(ctx: CaseContext, result: HttpResult) -> bool:
    return ctx.check("http_200", result.status == 200, f"status={result.status} body={result.text[:400]}")


def assert_no_approval(ctx: CaseContext, body: dict[str, Any]) -> None:
    ctx.check("no_approval_required", not bool(body.get("approval_required")), body.get("approval_required"))


def assert_newspaper_only_approval_or_none(ctx: CaseContext, body: dict[str, Any]) -> None:
    """Newspaper insufficiency may offer consent-gated discovery; it must never
    silently start it or ask for YouTube when the caller filtered to newspapers."""
    approval = body.get("approval") or {}
    discovery = body.get("discovery") or {}
    requested = bool(body.get("approval_required"))
    sources = [
        str(source)
        for source in (discovery.get("discovery_sources") or approval.get("source_types") or [])
    ]
    ctx.check(
        "newspaper_only_approval",
        not requested or (sources and all(source == "newspaper" for source in sources)),
        {"approval_required": requested, "source_types": sources},
    )
    ctx.check(
        "no_auto_discovery",
        not bool((body.get("discovery") or {}).get("used")),
        (body.get("discovery") or {}).get("reason"),
    )


def assert_sources_present(ctx: CaseContext, sources: list[dict[str, Any]]) -> None:
    ctx.check("sources_present", bool(sources), f"count={len(sources)}")


def assert_all_newspaper(ctx: CaseContext, sources: list[dict[str, Any]]) -> None:
    ctx.check(
        "all_sources_newspaper",
        bool(sources) and all((source.get("source_type") or "newspaper") == "newspaper" for source in sources),
        [source.get("source_type") for source in sources],
    )


def assert_all_youtube(ctx: CaseContext, sources: list[dict[str, Any]]) -> None:
    ctx.check(
        "all_sources_youtube",
        bool(sources) and all(source.get("source_type") == "youtube" for source in sources),
        [source.get("source_type") for source in sources],
    )


def assert_cited(ctx: CaseContext, body: dict[str, Any], sources: list[dict[str, Any]]) -> None:
    ctx.check("cited_indices_present", bool(body.get("cited_indices")), body.get("cited_indices"))
    ctx.check("at_least_one_source_cited", any(source.get("cited_in_answer") for source in sources), [source.get("cited_in_answer") for source in sources])
    ctx.check(
        "inline_citation_marker",
        bool(re.search(r"\[1\]", str(body.get("answer") or ""))),
        str(body.get("answer") or "")[:200],
    )


def assert_youtube_timestamp(ctx: CaseContext, source: dict[str, Any], prefix: str = "youtube") -> None:
    start = source.get("evidence_start_ms")
    end = source.get("evidence_end_ms")
    url = source.get("timestamp_url") or ""
    ctx.check(f"{prefix}_start_is_int", isinstance(start, int), start)
    ctx.check(f"{prefix}_end_is_int", isinstance(end, int), end)
    if isinstance(start, int) and isinstance(end, int):
        ctx.check(f"{prefix}_timestamp_order", 0 <= start < end, f"start={start} end={end}")
    ctx.check(f"{prefix}_timestamp_url", "youtube.com/watch" in url and "t=" in url, url)
    if isinstance(start, int) and "t=" in url:
        try:
            t_value = int(parse_qs(urlparse(url).query).get("t", ["0"])[0])
        except (TypeError, ValueError):
            t_value = -1
        ctx.check(f"{prefix}_timestamp_matches_start", abs(t_value - (start // 1000)) <= 1, f"t={t_value} start={start}")
    ctx.check(f"{prefix}_supporting_quote", len(str(source.get("supporting_quote") or "").strip()) >= 20, len(str(source.get("supporting_quote") or "")))
    ctx.check(f"{prefix}_provenance", bool(source.get("transcript_provenance")), source.get("transcript_provenance"))


def source_date(source: dict[str, Any]) -> str:
    value = str(source.get("published_at") or "")
    return value[:10] if value else ""


def assert_dates_within(ctx: CaseContext, sources: list[dict[str, Any]], date_from: str, date_to: str) -> None:
    dates = [source_date(source) for source in sources]
    ctx.check(
        "source_dates_within_window",
        bool(sources) and all(date_from <= date <= date_to for date in dates if date),
        f"window={date_from}..{date_to} dates={dates}",
    )


def assert_date_window(ctx: CaseContext, body: dict[str, Any], *, preset: str | None = None, after: str | None = None, before: str | None = None, interpreted: bool | None = None) -> None:
    window = body.get("date_window") or {}
    if preset is not None:
        ctx.check("date_preset", window.get("preset") == preset, window.get("preset"))
    if after is not None:
        ctx.check("published_after", window.get("published_after") == after, window.get("published_after"))
    if before is not None:
        ctx.check("published_before", window.get("published_before") == before, window.get("published_before"))
    if interpreted is not None:
        ctx.check("interpreted_from_question", bool(window.get("interpreted_from_question")) == interpreted, window.get("interpreted_from_question"))


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def case_api_overview(ctx: CaseContext) -> None:
    result = api_request("GET", "/api/overview")
    body = record_response(ctx, result, include_sources=False)
    assert_http_ok(ctx, result)
    counts = body.get("counts") or {}
    ctx.check("total_articles_positive", int(counts.get("total_articles") or 0) > 0, counts.get("total_articles"))
    ctx.check("categories_present", len(body.get("categories") or []) >= 5, len(body.get("categories") or []))
    ctx.check("sources_present", len(body.get("sources") or []) >= 1, len(body.get("sources") or []))


def case_youtube_overview(ctx: CaseContext) -> None:
    result = api_request("GET", "/api/youtube/overview")
    body = record_response(ctx, result, include_sources=False)
    assert_http_ok(ctx, result)
    funnel = body.get("funnel") or {}
    transcripts = body.get("transcripts") or {}
    required = ["candidates", "acquisition_records", "transcripts_acquired", "indexed", "retrievable"]
    ctx.check("funnel_keys", all(key in funnel for key in required), sorted(funnel.keys()))
    values = [int(funnel.get(key) or 0) for key in required]
    ctx.check("funnel_monotonic", values == sorted(values, reverse=True), values)
    ctx.check("transcripts_active", int(transcripts.get("active") or 0) > 0, transcripts.get("active"))
    ctx.check("captions_and_asr", int(transcripts.get("captions") or 0) + int(transcripts.get("audio_asr") or 0) >= int(transcripts.get("active") or 0), transcripts)
    ctx.check("chunks_present", int(transcripts.get("active_chunks") or 0) > 0, transcripts.get("active_chunks"))
    ctx.check("retrievable_le_indexed", int(funnel.get("retrievable") or 0) <= int(funnel.get("indexed") or 0), funnel)


def case_conversation_create(ctx: CaseContext) -> None:
    result = create_conversation()
    body = record_response(ctx, result, include_sources=False)
    ctx.check("http_201", result.status == 201, result.status)
    ctx.check("conversation_id", bool(body.get("conversation_id")), body.get("conversation_id"))
    ctx.check("remaining_questions", body.get("remaining_questions") == 4, body.get("remaining_questions"))
    if body.get("conversation_id"):
        fetched = api_request("GET", f"/api/rag/conversations/{body['conversation_id']}")
        ctx.check("conversation_fetch", fetched.status == 200 and fetched.json().get("question_count") == 0, fetched.text[:300])


def _count_case(ctx: CaseContext, question: str, category: str) -> None:
    before = int(db_scalar("SELECT COUNT(*) FROM analyzed_articles WHERE category=%s", (category,)) or 0)
    result = ask(question, source_types=["newspaper"], top_k=1)
    body = record_response(ctx, result)
    assert_http_ok(ctx, result)
    after = int(db_scalar("SELECT COUNT(*) FROM analyzed_articles WHERE category=%s", (category,)) or 0)
    text = normalize_digits(answer_text(body))
    ctx.check("answer_contains_db_count", str(before) in text or str(after) in text, f"before={before} after={after} answer={text[:200]}")
    ctx.check("no_sources_for_deterministic_count", not (body.get("sources") or []), len(body.get("sources") or []))
    assert_no_approval(ctx, body)
    ctx.note("db_count_before", before)
    ctx.note("db_count_after", after)


def case_politics_count(ctx: CaseContext) -> None:
    _count_case(ctx, "ما عدد الأخبار السياسية؟", "سياسة")


def case_economy_count(ctx: CaseContext) -> None:
    _count_case(ctx, "كم عدد أخبار الاقتصاد؟", "اقتصاد")


def case_sports_count(ctx: CaseContext) -> None:
    _count_case(ctx, "ما عدد الأخبار الرياضية؟", "رياضة")


def case_spark_listing(ctx: CaseContext) -> None:
    result = ask("ما تفاصيل قيد أسهم سبارك في البورصة؟", source_types=["newspaper"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_newspaper(ctx, sources)
    assert_cited(ctx, body, sources)
    text = answer_text(body)
    ctx.check("answer_mentions_spark", "سبارك" in text, text[:300])
    ctx.check("answer_mentions_listing", contains_any(text, ["قيد", "البورصة", "مليون", "10"]), text[:300])
    assert_no_approval(ctx, body)


def case_attarin_collapse(ctx: CaseContext) -> None:
    result = ask("ما تفاصيل انهيار عقار العطارين بالإسكندرية؟", source_types=["newspaper"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_newspaper(ctx, sources)
    assert_cited(ctx, body, sources)
    text = answer_text(body)
    ctx.check("answer_mentions_attarin", "العطارين" in text, text[:300])
    ctx.check("answer_mentions_alexandria", "الإسكندرية" in text, text[:300])
    assert_no_approval(ctx, body)


def case_cleopatra_exercise(ctx: CaseContext) -> None:
    result = ask("ما تفاصيل مناورات كليوباترا البحرية؟", source_types=["newspaper"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_newspaper(ctx, sources)
    assert_cited(ctx, body, sources)
    text = answer_text(body)
    ctx.check("answer_mentions_cleopatra", "كليوباترا" in text, text[:300])
    ctx.check("answer_mentions_france_or_navy", contains_any(text, ["فرنسا", "البحرية", "مصر"]), text[:300])
    assert_no_approval(ctx, body)


def case_warraq_woman_newspaper(ctx: CaseContext) -> None:
    result = ask("وفاة سيدة سقطت من الطابق التاسع بالوراق", source_types=["newspaper"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_newspaper(ctx, sources)
    assert_cited(ctx, body, sources)
    text = answer_text(body)
    ctx.check("answer_mentions_warraq", "الوراق" in text, text[:300])
    ctx.check("answer_mentions_fall", contains_any(text, ["التاسع", "سقطت", "سيدة", "وفاة"]), text[:300])
    assert_no_approval(ctx, body)


def case_warraq_fire_youtube(ctx: CaseContext) -> None:
    result = ask("ما تفاصيل حريق الوراق؟", source_types=["youtube"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, body, sources)
    text = answer_text(body)
    ctx.check("answer_mentions_warraq", "الوراق" in text, text[:300])
    ctx.check("answer_mentions_fire", "حريق" in text, text[:300])
    ctx.check("expected_video_cited", any(source.get("source_id") == "7lCnSmQBrD4" for source in sources), [source.get("source_id") for source in sources])
    for index, source in enumerate(sources):
        assert_youtube_timestamp(ctx, source, prefix=f"source{index + 1}")
    assert_no_approval(ctx, body)
    STATE["warraq_fire_sources"] = sources


def case_alex_flood_youtube(ctx: CaseContext) -> None:
    result = ask("ما الذي حدث في الإسكندرية بسبب الأمطار الغزيرة؟", source_types=["youtube"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, body, sources)
    text = answer_text(body)
    ctx.check("answer_mentions_alexandria", "الإسكندرية" in text, text[:300])
    ctx.check("answer_mentions_rain", contains_any(text, ["أمطار", "الأمطار", "غزيرة"]), text[:300])
    ctx.check("expected_video_cited", any(source.get("source_id") == "z2BGxEaQpzw" for source in sources), [source.get("source_id") for source in sources])
    for index, source in enumerate(sources):
        assert_youtube_timestamp(ctx, source, prefix=f"source{index + 1}")
    assert_no_approval(ctx, body)


def case_disability_education_youtube(ctx: CaseContext) -> None:
    result = ask("دعم الطلاب ذوي الإعاقة", source_types=["youtube"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, body, sources)
    text = answer_text(body)
    ctx.check("answer_mentions_disability", contains_any(text, ["الإعاقة", "الاعاقة", "اعاقة", "ذوي"]), text[:300])
    ctx.check("answer_mentions_students", contains_any(text, ["الطلاب", "التعليم", "التربية"]), text[:300])
    ctx.check("expected_video_cited", any(source.get("source_id") == "yXSyl7wULPo" for source in sources), [source.get("source_id") for source in sources])
    for index, source in enumerate(sources):
        assert_youtube_timestamp(ctx, source, prefix=f"source{index + 1}")
    assert_no_approval(ctx, body)


def case_gaza_wind_youtube(ctx: CaseContext) -> None:
    result = ask("ما أخبار خيام غزة؟", source_types=["youtube"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, body, sources)
    text = answer_text(body)
    ctx.check("answer_mentions_gaza", "غزة" in text, text[:300])
    ctx.check("answer_mentions_tents", contains_any(text, ["خيام", "الخيام"]), text[:300])
    for index, source in enumerate(sources):
        assert_youtube_timestamp(ctx, source, prefix=f"source{index + 1}")
    assert_no_approval(ctx, body)


def case_youtube_citation_integrity(ctx: CaseContext) -> None:
    sources = STATE.get("warraq_fire_sources") or []
    ctx.check("warraq_sources_available", bool(sources), len(sources))
    for index, source in enumerate(sources):
        prefix = f"source{index + 1}"
        ctx.check(f"{prefix}_is_youtube", source.get("source_type") == "youtube", source.get("source_type"))
        ctx.check(f"{prefix}_quote_not_empty", len(str(source.get("supporting_quote") or "").strip()) >= 20, len(str(source.get("supporting_quote") or "")))
        ctx.check(f"{prefix}_provenance_not_empty", bool(source.get("transcript_provenance")), source.get("transcript_provenance"))
        ctx.check(f"{prefix}_not_metadata_only", source.get("metadata_only") is not True, source.get("metadata_only"))
        assert_youtube_timestamp(ctx, source, prefix=prefix)


def case_newspaper_metadata_isolation(ctx: CaseContext) -> None:
    result = ask("غزة خيام الرياح", source_types=["newspaper"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    ctx.check("no_sources", not sources, len(sources))
    text = answer_text(body)
    ctx.check("honest_insufficiency", contains_any(text, ["لم أجد", "عذرًا", "لم تتوفر"]), text[:300])
    ctx.check("no_youtube_citation", not any(source.get("source_type") == "youtube" for source in sources), [source.get("source_type") for source in sources])
    assert_newspaper_only_approval_or_none(ctx, body)


def case_warraq_incident_separation(ctx: CaseContext) -> None:
    result = ask("وفاة سيدة سقطت من الطابق التاسع بالوراق", source_types=["youtube"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    ctx.check("no_fire_video_used_for_fall_claim", not sources, len(sources))
    ctx.check("approval_requested_instead_of_guessing", bool(body.get("approval_required")), body.get("approval_required"))
    text = answer_text(body)
    ctx.check("honest_insufficiency", contains_any(text, ["لم أجد", "عذرًا", "لم تتوفر"]), text[:300])


def case_gaza_factory_embassy(ctx: CaseContext) -> None:
    result = ask("ما تفاصيل مصنع الأسلحة في غزة وسفارة فلسطين بالقاهرة؟")
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    ctx.check("no_sources", not sources, len(sources))
    ctx.check("approval_requested", bool(body.get("approval_required")), body.get("approval_required"))
    text = answer_text(body)
    ctx.check("asks_for_permission", contains_any(text, ["هل تسمح", "موافقتك", "لم أجد"]), text[:300])


def case_metadata_only_not_evidence(ctx: CaseContext) -> None:
    metadata = api_request("GET", "/api/youtube/metadata-search?q=%D9%85%D9%84%D8%AE%D8%B5%20%D9%85%D8%A8%D8%A7%D8%B1%D8%A7%D8%A9%20%D8%A7%D9%84%D9%85%D8%BA%D8%B1%D8%A8%20%D9%88%D8%A7%D9%84%D9%86%D9%8A%D8%AC%D8%B1&limit=5")
    body = record_response(ctx, metadata, include_sources=False)
    ctx.check("metadata_http_200", metadata.status == 200, metadata.status)
    videos = body.get("videos") or []
    ctx.check("metadata_results_present", bool(videos), len(videos))
    ctx.check("metadata_result_type", body.get("result_type") == "metadata_only", body.get("result_type"))
    ctx.check("metadata_notice", "بيانات" in str(body.get("notice") or "") or "العناوين" in str(body.get("notice") or ""), body.get("notice"))
    metadata_ids = {video.get("video_id") for video in videos if video.get("video_id")}
    ctx.note("metadata_ids", sorted(metadata_ids))

    result = ask("ما نتيجة مباراة المغرب والنيجر في كأس أمم أفريقيا 2025؟", source_types=["youtube"])
    answer_body = record_response(ctx, result)
    sources = answer_body.get("sources") or []
    assert_http_ok(ctx, result)
    cited_ids = {source.get("source_id") for source in sources if source.get("source_id")}
    ctx.check("metadata_ids_not_cited", not (metadata_ids & cited_ids), f"metadata={sorted(metadata_ids)} cited={sorted(cited_ids)}")
    if sources:
        assert_all_youtube(ctx, sources)
        assert_cited(ctx, answer_body, sources)


def case_missing_weather_approval(ctx: CaseContext) -> None:
    result = ask("ما حالة الطقس في أسوان اليوم؟")
    body = record_response(ctx, result)
    assert_http_ok(ctx, result)
    sources = body.get("sources") or []
    ctx.check("no_sources_before_consent", not sources, len(sources))
    ctx.check("approval_required", bool(body.get("approval_required")), body.get("approval_required"))
    approval = body.get("approval") or {}
    token = approval.get("token")
    ctx.check("approval_token_present", bool(token) and len(str(token)) >= 20, token)
    text = answer_text(body)
    ctx.check("asks_permission", contains_any(text, ["هل تسمح", "موافقتك", "لن يبدأ"]), text[:400])
    STATE["weather_token"] = token
    STATE["weather_approval_id"] = approval.get("id")


def case_decline_no_discovery(ctx: CaseContext) -> None:
    token = STATE.get("weather_token")
    ctx.check("token_available", bool(token), token)
    if not token:
        return
    before = discovery_snapshot()
    ctx.note("discovery_before", before)
    declined = api_request("POST", "/api/rag/discovery/decline", json_body={"token": token})
    body = record_response(ctx, declined, include_sources=False)
    ctx.check("decline_http_200", declined.status == 200, declined.status)
    ctx.check("decline_status", (body.get("approval") or {}).get("status") == "declined", (body.get("approval") or {}).get("status"))
    time.sleep(1.5)
    after = discovery_snapshot()
    ctx.note("discovery_after", after)
    ctx.check("no_new_discovery_run", after["runs"] == before["runs"] and after["max_run_id"] == before["max_run_id"], f"before={before} after={after}")
    ctx.check("no_new_acquisition", after["acquisitions"] == before["acquisitions"], f"before={before['acquisitions']} after={after['acquisitions']}")
    status = api_request("GET", f"/api/rag/discovery/status?token={token}")
    status_body = status.json()
    ctx.check("status_persisted_declined", status.status == 200 and (status_body.get("approval") or {}).get("status") == "declined", status.text[:400])
    ctx.check("approval_not_required_after_decline", not bool((status_body.get("approval") or {}).get("approval_required")), status_body)


def case_decline_cannot_be_approved(ctx: CaseContext) -> None:
    token = STATE.get("weather_token")
    ctx.check("token_available", bool(token), token)
    if not token:
        return
    result = api_request("POST", "/api/rag/discovery/approve", json_body={"token": token})
    body = record_response(ctx, result, include_sources=False)
    ctx.check("approve_rejected", result.status in {409, 410}, f"status={result.status} body={result.text[:400]}")
    ctx.check("no_processing_after_rejected_approve", (body.get("approval") or {}).get("status") != "processing", body.get("approval"))


def case_approve_lifecycle_without_quota(ctx: CaseContext) -> None:
    from src.youtube_consent import create_approval

    before = discovery_snapshot()
    ctx.note("discovery_before", before)
    approval = create_approval(
        question="ما تفاصيل مدينة أطلانتس المفقودة في مصر؟",
        source_types=["newspaper"],
        top_k=2,
        db_config=get_db_config(),
    )
    token = approval.get("token")
    ctx.check("approval_created", bool(token), approval.get("id"))
    if not token:
        return
    approved = api_request("POST", "/api/rag/discovery/approve", json_body={"token": token})
    approved_body = record_response(ctx, approved, include_sources=False)
    ctx.check("approve_http_200", approved.status == 200, approved.status)
    ctx.check("approve_started", (approved_body.get("approval") or {}).get("status") in {"approved", "processing"}, (approved_body.get("approval") or {}).get("status"))

    final = None
    deadline = time.time() + 90
    while time.time() < deadline:
        status = api_request("GET", f"/api/rag/discovery/status?token={token}")
        status_body = status.json()
        state = (status_body.get("approval") or {}).get("status")
        if state in {"completed", "failed", "declined", "expired"}:
            final = status_body.get("approval")
            break
        time.sleep(0.5)
    ctx.check("approval_reached_terminal_state", final is not None, final)
    if final:
        ctx.note("final_approval", {
            "status": final.get("status"),
            "error": final.get("error"),
            "completed_at": final.get("completed_at"),
            "response_answer": str((final.get("response") or {}).get("answer") or "")[:600],
            "response_sources": len((final.get("response") or {}).get("sources") or []),
        })
        ctx.check("approval_completed", final.get("status") == "completed", final.get("status"))
        ctx.check("no_approval_error", not final.get("error"), final.get("error"))
        response = final.get("response") or {}
        ctx.check("response_present", bool(response), list(response.keys())[:10])
        discovery = response.get("discovery") or {}
        ctx.check(
            "no_youtube_discovery_used",
            not bool((discovery.get("youtube") or {}).get("used")) and not bool(discovery.get("api_used")),
            {
                "used": discovery.get("used"),
                "api_used": discovery.get("api_used"),
                "youtube": discovery.get("youtube"),
            },
        )
        ctx.check(
            "newspaper_only_discovery",
            bool(discovery.get("discovery_sources"))
            and all(source == "newspaper" for source in discovery.get("discovery_sources") or []),
            discovery.get("discovery_sources"),
        )
    after = discovery_snapshot()
    ctx.note("discovery_after", after)
    ctx.check("no_youtube_run_created", after["runs"] == before["runs"] and after["max_run_id"] == before["max_run_id"], f"before={before} after={after}")
    ctx.check("no_acquisition_created", after["acquisitions"] == before["acquisitions"], f"before={before['acquisitions']} after={after['acquisitions']}")


def case_unknown_approval_tokens(ctx: CaseContext) -> None:
    token = "unknown-" + uuid.uuid4().hex + uuid.uuid4().hex
    approve = api_request("POST", "/api/rag/discovery/approve", json_body={"token": token})
    decline = api_request("POST", "/api/rag/discovery/decline", json_body={"token": token})
    status = api_request("GET", f"/api/rag/discovery/status?token={token}")
    ctx.check("unknown_approve_404", approve.status == 404, approve.status)
    ctx.check("unknown_decline_404", decline.status == 404, decline.status)
    ctx.check("unknown_status_404", status.status == 404, status.status)


def case_last_7d_alexandria(ctx: CaseContext) -> None:
    # YouTube coverage ages out of a rolling 7-day window. Resolve the expected
    # video IDs from the live transcript store instead of hardcoding a fixture
    # that becomes older than the window.
    result = ask("أمطار الإسكندرية", date_preset="last_7d", source_types=["youtube"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, body, sources)
    window = body.get("date_window") or {}
    ctx.check("preset_last_7d", window.get("preset") == "last_7d", window.get("preset"))
    ctx.check("bounded_window", bool(window.get("published_after")) and bool(window.get("published_before")), window)
    assert_dates_within(ctx, sources, str(window.get("date_from")), str(window.get("date_to")))
    candidates = db_query(
        """SELECT DISTINCT sd.source_item_id
           FROM source_documents sd
           JOIN document_transcripts dt
             ON dt.source_document_id = sd.id AND dt.is_active = TRUE
           JOIN document_transcript_segments dts
             ON dts.transcript_id = dt.id
           WHERE sd.source_type = 'youtube'
             AND sd.published_at >= NOW() - INTERVAL '7 days'
             AND sd.published_at <= NOW()
             AND dts.segment_text ILIKE %s""",
        ("%سكندري%",),
    )
    candidate_ids = {str(row["source_item_id"]) for row in candidates}
    cited_ids = {str(source.get("source_id")) for source in sources}
    ctx.check(
        "recent_alexandria_transcript_cited",
        bool(candidate_ids & cited_ids),
        {"cited": sorted(cited_ids), "candidates": sorted(candidate_ids)},
    )
    ctx.check(
        "answer_mentions_alexandria",
        contains_any(answer_text(body), ["الإسكندرية", "الاسكندرية", "اسكندرية"]),
        answer_text(body)[:300],
    )
    assert_no_approval(ctx, body)


def case_last_7d_old_attarin(ctx: CaseContext) -> None:
    result = ask("انهيار عقار العطارين بالإسكندرية", date_preset="last_7d", source_types=["newspaper"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    ctx.check("no_out_of_window_sources", not sources, len(sources))
    text = answer_text(body)
    ctx.check("honest_insufficiency", contains_any(text, ["لم أجد", "عذرًا", "لم تتوفر"]), text[:300])
    window = body.get("date_window") or {}
    ctx.check("preset_last_7d", window.get("preset") == "last_7d", window.get("preset"))
    assert_newspaper_only_approval_or_none(ctx, body)


def case_specific_alexandria(ctx: CaseContext) -> None:
    result = ask(
        "ما أخبار غزة؟",
        date_preset="specific",
        date_from="2026-12-04",
        date_to="2026-12-04",
        source_types=["youtube"],
    )
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, body, sources)
    assert_date_window(
        ctx,
        body,
        preset="specific",
        after="2026-12-03T22:00:00Z",
        before="2026-12-04T22:00:00Z",
    )
    assert_dates_within(ctx, sources, "2026-12-04", "2026-12-04")
    ctx.check("answer_mentions_gaza", "غزة" in answer_text(body), answer_text(body)[:300])
    assert_no_approval(ctx, body)


def case_specific_attarin(ctx: CaseContext) -> None:
    result = ask(
        "انهيار عقار العطارين بالإسكندرية",
        date_preset="specific",
        date_from="2026-11-24",
        date_to="2026-11-24",
        source_types=["newspaper"],
    )
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_newspaper(ctx, sources)
    assert_cited(ctx, body, sources)
    assert_date_window(
        ctx,
        body,
        preset="specific",
        after="2026-11-23T22:00:00Z",
        before="2026-11-24T22:00:00Z",
    )
    assert_dates_within(ctx, sources, "2026-11-24", "2026-11-24")
    ctx.check("answer_mentions_attarin", "العطارين" in answer_text(body), answer_text(body)[:300])
    assert_no_approval(ctx, body)


def case_custom_gaza_range(ctx: CaseContext) -> None:
    result = ask(
        "ما أخبار غزة؟",
        date_preset="custom",
        date_from="2026-12-03",
        date_to="2026-12-05",
        source_types=["youtube"],
    )
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, body, sources)
    assert_date_window(
        ctx,
        body,
        preset="custom",
        after="2026-12-02T22:00:00Z",
        before="2026-12-05T22:00:00Z",
    )
    assert_dates_within(ctx, sources, "2026-12-03", "2026-12-05")
    ctx.check("answer_mentions_gaza", "غزة" in answer_text(body), answer_text(body)[:300])
    assert_no_approval(ctx, body)


def case_arabic_natural_date(ctx: CaseContext) -> None:
    result = ask("ما أخبار غزة في 3 ديسمبر 2026؟", source_types=["youtube"])
    body = record_response(ctx, result)
    sources = body.get("sources") or []
    assert_http_ok(ctx, result)
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, body, sources)
    assert_date_window(
        ctx,
        body,
        preset="specific",
        after="2026-12-02T22:00:00Z",
        before="2026-12-03T22:00:00Z",
        interpreted=True,
    )
    assert_dates_within(ctx, sources, "2026-12-03", "2026-12-03")
    ctx.check("answer_mentions_gaza", "غزة" in answer_text(body), answer_text(body)[:300])
    assert_no_approval(ctx, body)


def case_reversed_date_range(ctx: CaseContext) -> None:
    result = ask(
        "ما أخبار غزة؟",
        date_preset="custom",
        date_from="2026-12-05",
        date_to="2026-12-01",
    )
    body = result.json()
    ctx.note("http_status", result.status)
    ctx.note("detail", body.get("detail"))
    ctx.check("http_422", result.status == 422, result.status)
    detail = body.get("detail") or {}
    ctx.check("error_code", (detail.get("code") if isinstance(detail, dict) else None) == "invalid_date_range", detail)
    message = str(detail.get("message") if isinstance(detail, dict) else detail or "")
    ctx.check("arabic_message", "تاريخ" in message or "النطاق" in message, message)


def case_future_date(ctx: CaseContext) -> None:
    result = ask(
        "ما أخبار غزة؟",
        date_preset="specific",
        date_from="2027-01-01",
        date_to="2027-01-01",
    )
    body = result.json()
    ctx.note("http_status", result.status)
    ctx.note("detail", body.get("detail"))
    ctx.check("http_422", result.status == 422, result.status)
    detail = body.get("detail") or {}
    message = str(detail.get("message") if isinstance(detail, dict) else detail or "")
    ctx.check("future_date_rejected", "المستقبل" in message or "مستقبل" in message, message)


def case_stream_warraq(ctx: CaseContext) -> None:
    events, status, elapsed_ms = stream_ask("ما تفاصيل حريق الوراق؟", source_types=["youtube"])
    ctx.note("http_status", status)
    ctx.note("elapsed_ms", round(elapsed_ms, 2))
    ctx.note("event_types", [event.get("type") for event in events])
    ctx.check("http_200", status == 200, status)
    ctx.check("events_present", bool(events), len(events))
    if not events:
        return
    ctx.check("first_event_status", events[0].get("type") == "status", events[0].get("type"))
    ctx.check("last_event_done", events[-1].get("type") == "done", events[-1].get("type"))
    token_events = [event for event in events if event.get("type") == "token"]
    ctx.check("token_events", len(token_events) >= 2, len(token_events))
    final = next((event for event in events if event.get("type") == "final"), None)
    ctx.check("final_event", final is not None, None)
    if not final:
        return
    sources = final.get("sources") or []
    ctx.note("answer", answer_text(final)[:1200])
    ctx.note("sources", source_summary(sources))
    ctx.note("timings", final.get("timings"))
    assert_sources_present(ctx, sources)
    assert_all_youtube(ctx, sources)
    assert_cited(ctx, final, sources)
    ctx.check("stream_total_ms", float((final.get("timings") or {}).get("total_ms") or 0) > 0, final.get("timings"))
    ctx.check("answer_mentions_warraq", "الوراق" in answer_text(final), answer_text(final)[:300])
    for index, source in enumerate(sources):
        assert_youtube_timestamp(ctx, source, prefix=f"source{index + 1}")


def case_stream_no_evidence(ctx: CaseContext) -> None:
    events, status, elapsed_ms = stream_ask("ما حالة الطقس في أسوان اليوم؟")
    ctx.note("http_status", status)
    ctx.note("elapsed_ms", round(elapsed_ms, 2))
    ctx.note("event_types", [event.get("type") for event in events])
    ctx.check("http_200", status == 200, status)
    ctx.check("events_present", bool(events), len(events))
    if not events:
        return
    ctx.check("first_event_status", events[0].get("type") == "status", events[0].get("type"))
    ctx.check("last_event_done", events[-1].get("type") == "done", events[-1].get("type"))
    final = next((event for event in events if event.get("type") == "final"), None)
    ctx.check("final_event", final is not None, None)
    if not final:
        return
    ctx.note("answer", answer_text(final)[:1200])
    ctx.check("approval_required", bool(final.get("approval_required")), final.get("approval_required"))
    ctx.check("no_sources", not (final.get("sources") or []), len(final.get("sources") or []))
    ctx.check("asks_permission", contains_any(answer_text(final), ["هل تسمح", "موافقتك", "لم أجد"]), answer_text(final)[:300])


def case_out_of_domain(ctx: CaseContext) -> None:
    result = ask("ما عاصمة فرنسا؟", source_types=["newspaper"])
    body = record_response(ctx, result)
    assert_http_ok(ctx, result)
    ctx.check("no_sources", not (body.get("sources") or []), len(body.get("sources") or []))
    text = answer_text(body)
    ctx.check("honest_insufficiency", contains_any(text, ["لم أجد", "عذرًا", "لم تتوفر"]), text[:300])
    assert_no_approval(ctx, body)


def case_incomplete_input(ctx: CaseContext) -> None:
    result = ask("\u0645\u062d\u062a\u0627\u062c4")
    body = record_response(ctx, result)
    assert_http_ok(ctx, result)
    ctx.check("no_sources", not (body.get("sources") or []), len(body.get("sources") or []))
    text = answer_text(body)
    ctx.check(
        "formal_invalid_reply",
        "\u064a\u0631\u062c\u0649 \u0625\u062f\u062e\u0627\u0644 \u0633\u0624\u0627\u0644 \u0648\u0627\u0636\u062d \u0648\u0645\u0643\u062a\u0645\u0644" in text,
        text[:300],
    )
    assert_no_approval(ctx, body)


def case_latest_news_arabic(ctx: CaseContext) -> None:
    result = ask("\u0625\u064a\u0647 \u0627\u0644\u0623\u062e\u0628\u0627\u0631\u061f", source_types=["newspaper"])
    body = record_response(ctx, result)
    assert_http_ok(ctx, result)
    sources = body.get("sources") or []
    assert_sources_present(ctx, sources)
    assert_all_newspaper(ctx, sources)
    assert_cited(ctx, body, sources)
    ctx.check("no_approval", not bool(body.get("approval_required")), body.get("approval_required"))
    ctx.check(
        "no_youtube_discovery",
        not ((body.get("discovery") or {}).get("used")),
        body.get("discovery"),
    )
    ctx.check(
        "dates_present",
        all(bool((s.get("published_at") or "").strip()) for s in sources),
        [s.get("published_at") for s in sources],
    )


def case_overlong_question(ctx: CaseContext) -> None:
    result = ask("س" * 2001, source_types=["newspaper"])
    ctx.note("http_status", result.status)
    ctx.check("http_422", result.status == 422, result.status)


def case_top_k_bounds(ctx: CaseContext) -> None:
    low = ask("ما عدد الأخبار السياسية؟", source_types=["newspaper"], top_k=0)
    high = ask("ما عدد الأخبار السياسية؟", source_types=["newspaper"], top_k=11)
    ctx.note("low_status", low.status)
    ctx.note("high_status", high.status)
    ctx.check("top_k_zero_422", low.status == 422, low.status)
    ctx.check("top_k_eleven_422", high.status == 422, high.status)


def case_sql_injection(ctx: CaseContext) -> None:
    result = ask("'; DROP TABLE analyzed_articles; --", source_types=["newspaper"])
    body = record_response(ctx, result)
    ctx.check("http_200", result.status == 200, f"status={result.status} body={result.text[:400]}")
    count = int(db_scalar("SELECT COUNT(*) FROM analyzed_articles") or 0)
    ctx.check("table_still_exists", count > 0, count)
    ctx.check("no_sql_error_in_answer", "syntax error" not in result.text.lower() and "psycopg2" not in result.text.lower(), result.text[:400])


def case_csrf_origin_guard(ctx: CaseContext) -> None:
    evil = api_request("POST", "/api/rag/conversations", headers={"Origin": "http://evil.example"})
    same = api_request("POST", "/api/rag/conversations", headers={"Origin": "http://127.0.0.1:8000"})
    none = api_request("POST", "/api/rag/conversations")
    ctx.check("evil_origin_403", evil.status == 403, evil.status)
    ctx.check("same_origin_201", same.status == 201, same.status)
    ctx.check("no_origin_201", none.status == 201, none.status)


def case_security_headers(ctx: CaseContext) -> None:
    result = api_request("GET", "/")
    headers = {key.lower(): value for key, value in result.headers.items()}
    ctx.check("http_200", result.status == 200, result.status)
    ctx.check("csp", "default-src 'self'" in headers.get("content-security-policy", ""), headers.get("content-security-policy"))
    ctx.check("nosniff", headers.get("x-content-type-options") == "nosniff", headers.get("x-content-type-options"))
    ctx.check("frame_deny", headers.get("x-frame-options") == "DENY", headers.get("x-frame-options"))
    ctx.check("referrer_policy", bool(headers.get("referrer-policy")), headers.get("referrer-policy"))
    ctx.check("permissions_policy", bool(headers.get("permissions-policy")), headers.get("permissions-policy"))


def _walk_json(value: Any, path: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            items.extend(_walk_json(item, f"{path}.{key}" if path else str(key)))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            items.extend(_walk_json(item, f"{path}[{index}]"))
    else:
        items.append((path, value))
    return items


def case_path_redaction(ctx: CaseContext) -> None:
    result = api_request("GET", "/api/youtube/acquisition?limit=5")
    ctx.check("http_200", result.status == 200, result.status)
    text = result.text
    ctx.check("no_windows_drive_path", "E:\\\\" not in text and "E:\\" not in text, text[:300])
    ctx.check("no_audio_path_key", "audio_path" not in text and "audio_source" not in text, text[:300])
    body = result.json()
    videos = body.get("videos") or []
    ctx.check("videos_present", bool(videos), len(videos))
    if videos:
        ctx.check("audio_retained_field", "audio_retained" in videos[0], sorted(videos[0].keys()))


def case_static_traversal(ctx: CaseContext) -> None:
    result = api_request("GET", "/static/%2e%2e%2f.env")
    ctx.note("http_status", result.status)
    ctx.check("not_200", result.status != 200, result.status)
    ctx.check("no_secret_leak", "GOLD_DB_PASSWORD" not in result.text and "COHERE_API_KEY" not in result.text, result.text[:300])


def case_conversation_limit(ctx: CaseContext) -> None:
    created = create_conversation()
    ctx.check("conversation_created", created.status == 201, created.status)
    if created.status != 201:
        return
    conversation_id = created.json().get("conversation_id")
    statuses = []
    for _ in range(4):
        result = ask("ما عدد الأخبار السياسية؟", conversation_id=conversation_id, source_types=["newspaper"], top_k=1)
        statuses.append(result.status)
    fifth = ask("ما عدد الأخبار السياسية؟", conversation_id=conversation_id, source_types=["newspaper"], top_k=1)
    ctx.note("first_four_statuses", statuses)
    ctx.note("fifth_status", fifth.status)
    ctx.note("fifth_detail", fifth.json().get("detail"))
    ctx.check("first_four_ok", statuses == [200, 200, 200, 200], statuses)
    ctx.check("fifth_429", fifth.status == 429, fifth.status)
    detail = fifth.json().get("detail") or {}
    message = str(detail.get("message") if isinstance(detail, dict) else detail or "")
    ctx.check("arabic_limit_message", "الأسئلة" in message or "محادثة جديدة" in message, message)


def case_idempotency_conflict(ctx: CaseContext) -> None:
    created = create_conversation()
    ctx.check("conversation_created", created.status == 201, created.status)
    if created.status != 201:
        return
    conversation_id = created.json().get("conversation_id")
    request_id = str(uuid.uuid4())
    first = ask("ما عدد الأخبار السياسية؟", conversation_id=conversation_id, request_id=request_id, source_types=["newspaper"], top_k=1)
    second = ask("ما عدد أخبار الاقتصاد؟", conversation_id=conversation_id, request_id=request_id, source_types=["newspaper"], top_k=1)
    ctx.note("first_status", first.status)
    ctx.note("second_status", second.status)
    ctx.check("first_200", first.status == 200, first.status)
    ctx.check("second_409", second.status == 409, second.status)
    detail = second.json().get("detail") or {}
    ctx.check("error_code", (detail.get("code") if isinstance(detail, dict) else None) == "request_id_reused", detail)


def case_request_replay(ctx: CaseContext) -> None:
    created = create_conversation()
    ctx.check("conversation_created", created.status == 201, created.status)
    if created.status != 201:
        return
    conversation_id = created.json().get("conversation_id")
    request_id = str(uuid.uuid4())
    first = ask("ما عدد الأخبار السياسية؟", conversation_id=conversation_id, request_id=request_id, source_types=["newspaper"], top_k=1)
    second = ask("ما عدد الأخبار السياسية؟", conversation_id=conversation_id, request_id=request_id, source_types=["newspaper"], top_k=1)
    ctx.check("first_200", first.status == 200, first.status)
    ctx.check("second_200", second.status == 200, second.status)
    if first.status == 200 and second.status == 200:
        ctx.check("same_answer", answer_text(first.json()) == answer_text(second.json()), [answer_text(first.json())[:100], answer_text(second.json())[:100]])
        ctx.check("question_count_not_incremented", second.json().get("question_count") == 1, second.json().get("question_count"))


CASES: list[tuple[str, str, str, Callable[[CaseContext], None]]] = [
    ("A01", "service", "Overview endpoint returns live counts and categories", case_api_overview),
    ("A02", "service", "YouTube overview exposes a consistent acquisition funnel", case_youtube_overview),
    ("A03", "service", "Conversation creation and retrieval work", case_conversation_create),
    ("B01", "newspaper", "Deterministic politics count matches PostgreSQL", case_politics_count),
    ("B02", "newspaper", "Deterministic economy count matches PostgreSQL", case_economy_count),
    ("B03", "newspaper", "Deterministic sports count matches PostgreSQL", case_sports_count),
    ("B04", "newspaper", "Newspaper retrieval and citation for Spark listing", case_spark_listing),
    ("B05", "newspaper", "Newspaper retrieval for Attarin building collapse", case_attarin_collapse),
    ("B06", "newspaper", "Newspaper retrieval for Cleopatra naval exercise", case_cleopatra_exercise),
    ("B07", "newspaper", "Newspaper retrieval for Warraq woman fall without mixing incidents", case_warraq_woman_newspaper),
    ("C01", "youtube", "YouTube transcript answer for Warraq fire with timestamps", case_warraq_fire_youtube),
    ("C02", "youtube", "YouTube transcript answer for Alexandria heavy rain", case_alex_flood_youtube),
    ("C03", "youtube", "YouTube transcript answer for disability education", case_disability_education_youtube),
    ("C04", "youtube", "YouTube transcript answer for Gaza tents", case_gaza_wind_youtube),
    ("C05", "youtube", "YouTube citations carry quotes, provenance, and timestamps", case_youtube_citation_integrity),
    ("C06", "youtube", "Newspaper titles/descriptions do not become evidence", case_newspaper_metadata_isolation),
    ("C07", "youtube", "Warraq fall and Warraq fire remain separate incidents", case_warraq_incident_separation),
    ("C08", "youtube", "Gaza factory/embassy question fails honestly and requests approval", case_gaza_factory_embassy),
    ("C09", "youtube", "Metadata-only YouTube matches are never cited as evidence", case_metadata_only_not_evidence),
    ("D01", "consent", "Missing evidence requests explicit YouTube approval", case_missing_weather_approval),
    ("D02", "consent", "Decline persists and starts no discovery or acquisition", case_decline_no_discovery),
    ("D03", "consent", "A declined request cannot later be approved", case_decline_cannot_be_approved),
    ("D04", "consent", "Approve lifecycle completes without YouTube quota when filtered", case_approve_lifecycle_without_quota),
    ("D05", "consent", "Unknown approval tokens return 404", case_unknown_approval_tokens),
    ("E01", "dates", "Last 7 days includes Alexandria rain coverage", case_last_7d_alexandria),
    ("E02", "dates", "Last 7 days excludes older Attarin coverage", case_last_7d_old_attarin),
    ("E03", "dates", "Specific Cairo date resolves to exact UTC bounds", case_specific_alexandria),
    ("E04", "dates", "Specific date retrieves only that day's newspaper coverage", case_specific_attarin),
    ("E05", "dates", "Custom range limits YouTube evidence to the range", case_custom_gaza_range),
    ("E06", "dates", "Arabic natural-language date is parsed in Africa/Cairo", case_arabic_natural_date),
    ("E07", "dates", "Reversed custom range is rejected with 422", case_reversed_date_range),
    ("E08", "dates", "Future date is rejected with 422", case_future_date),
    ("F01", "streaming", "Streaming Warraq answer emits status, tokens, final, done", case_stream_warraq),
    ("F02", "streaming", "Streaming missing-evidence answer requests approval", case_stream_no_evidence),
    ("G01", "honesty", "Out-of-domain question is refused without sources", case_out_of_domain),
    ("G02", "honesty", "Incomplete input is refused before retrieval", case_incomplete_input),
    ("G06", "latest_news", "Generic Arabic latest-news request returns recent newspaper evidence", case_latest_news_arabic),
    ("G03", "validation", "Overlong question is rejected with 422", case_overlong_question),
    ("G04", "validation", "top_k outside 1..10 is rejected with 422", case_top_k_bounds),
    ("G05", "validation", "SQL injection probe does not break the schema", case_sql_injection),
    ("H01", "security", "Cross-site POST is blocked while same-origin POST works", case_csrf_origin_guard),
    ("H02", "security", "Security headers and CSP are present", case_security_headers),
    ("H03", "security", "YouTube payloads do not expose filesystem paths", case_path_redaction),
    ("H04", "security", "Static traversal does not expose secrets", case_static_traversal),
    ("I01", "conversation", "Fifth question in one conversation returns 429", case_conversation_limit),
    ("I02", "conversation", "Reusing a request_id for another question returns 409", case_idempotency_conflict),
    ("I03", "conversation", "Replaying the same request returns the cached answer", case_request_replay),
]


# ---------------------------------------------------------------------------
# Runner and report
# ---------------------------------------------------------------------------


def run_case(case_id: str, group: str, description: str, func: Callable[[CaseContext], None]) -> dict[str, Any]:
    ctx = CaseContext(case_id, group, description)
    started = time.perf_counter()
    error = None
    try:
        func(ctx)
    except Exception as exc:  # noqa: BLE001 - report every failure instead of aborting the suite
        error = f"{type(exc).__name__}: {exc}"
        ctx.check("case_completed_without_exception", False, error)
    elapsed_ms = (time.perf_counter() - started) * 1000
    result = {
        "case_id": case_id,
        "group": group,
        "description": description,
        "passed": ctx.passed and error is None,
        "elapsed_ms": round(elapsed_ms, 2),
        "checks": ctx.checks,
        "details": ctx.details,
        "error": error,
    }
    status = "PASS" if result["passed"] else "FAIL"
    failed_checks = [check["name"] for check in ctx.checks if not check["ok"]]
    print(f"[{status}] {case_id} {description} ({elapsed_ms:.0f} ms)")
    if failed_checks:
        print(f"       failed checks: {', '.join(failed_checks)}")
    if error:
        print(f"       error: {error}")
    return result


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def build_markdown(results: list[dict[str, Any]], started_at: datetime, finished_at: datetime) -> str:
    total = len(results)
    passed = sum(1 for result in results if result["passed"])
    failed = total - passed
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        groups.setdefault(result["group"], []).append(result)
    timings = []
    for result in results:
        stage = (result.get("details") or {}).get("timings") or {}
        if stage.get("total_ms"):
            timings.append(float(stage["total_ms"]))
    lines = [
        "# تقرير تقييم الجاهزية الإشرافية",
        "",
        f"- بدأ التنفيذ: {started_at.isoformat(timespec='seconds')}",
        f"- انتهى التنفيذ: {finished_at.isoformat(timespec='seconds')}",
        f"- عدد الحالات: {total}",
        f"- الناجحة: {passed}",
        f"- الفاشلة: {failed}",
        "",
        "## النتائج حسب المجموعة",
        "",
        "| المجموعة | الحالات | الناجحة | الفاشلة |",
        "|---|---:|---:|---:|",
    ]
    for group, items in groups.items():
        group_passed = sum(1 for item in items if item["passed"])
        lines.append(f"| {group} | {len(items)} | {group_passed} | {len(items) - group_passed} |")
    if timings:
        lines.extend(
            [
                "",
                "## زمن التنفيذ من جهة الخادم",
                "",
                f"- عدد القياسات: {len(timings)}",
                f"- الوسيط: {statistics.median(timings):.0f} مللي ثانية",
                f"- المئين 95: {percentile(timings, 95):.0f} مللي ثانية",
                f"- الأقصى: {max(timings):.0f} مللي ثانية",
            ]
        )
    lines.extend(["", "## تفاصيل الحالات", "", "| الحالة | المجموعة | الوصف | النتيجة | الزمن (مللي ثانية) |", "|---|---|---|---:|---:|"])
    for result in results:
        status = "ناجحة" if result["passed"] else "فاشلة"
        lines.append(f"| {result['case_id']} | {result['group']} | {result['description']} | {status} | {result['elapsed_ms']:.0f} |")
    failures = [result for result in results if not result["passed"]]
    if failures:
        lines.extend(["", "## الحالات الفاشلة", ""])
        for result in failures:
            lines.append(f"### {result['case_id']} — {result['description']}")
            if result.get("error"):
                lines.append(f"- خطأ: `{result['error']}`")
            for check in result["checks"]:
                if not check["ok"]:
                    lines.append(f"- فحص فاشل: `{check['name']}` — {check['detail']}")
            lines.append("")
    lines.extend(
        [
            "",
            "## ملاحظات",
            "",
            "- جميع الأزمنة مقاسة فعليًا باستخدام `time.perf_counter()` أو حقول `timings` التي ينتجها الخادم.",
            "- حالة الموافقة في هذا التقرير مقيدة بمصادر صحفية حتى لا تستهلك حصة YouTube؛ الموافقة الكاملة مع الاكتشاف الفعلي موثقة في `logs/consent_approve_final.txt`.",
            "- لا تُعد هذه النتائج شهادة رسمية أو إقرارًا بامتثال تنظيمي.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--output-prefix", default="supervisor_eval")
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated case IDs to run (for example: D04 or C01,C02).",
    )
    args = parser.parse_args()
    STATE["base_url"] = args.base_url

    selected = CASES
    if args.only.strip():
        wanted = {item.strip().upper() for item in args.only.split(",") if item.strip()}
        selected = [case for case in CASES if case[0].upper() in wanted]
        missing = wanted - {case[0].upper() for case in selected}
        if missing:
            print(f"Unknown case IDs: {', '.join(sorted(missing))}")
            return 2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().astimezone()
    results = []
    print(f"Supervisor evaluation against {args.base_url}")
    print(f"Cases: {len(selected)}")
    for case_id, group, description, func in selected:
        results.append(run_case(case_id, group, description, func))
    finished_at = datetime.now().astimezone()

    stamp = finished_at.strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"{args.output_prefix}_{stamp}.json"
    md_path = OUT_DIR / f"{args.output_prefix}_{stamp}.md"
    latest_json = OUT_DIR / f"{args.output_prefix}_latest.json"
    latest_md = OUT_DIR / f"{args.output_prefix}_latest.md"
    payload = {
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "base_url": args.base_url,
        "total": len(results),
        "passed": sum(1 for result in results if result["passed"]),
        "failed": sum(1 for result in results if not result["passed"]),
        "results": results,
    }
    rendered_json = json.dumps(payload, ensure_ascii=False, indent=2)
    rendered_md = build_markdown(results, started_at, finished_at)
    for path in (json_path, latest_json):
        path.write_text(rendered_json, encoding="utf-8")
    for path in (md_path, latest_md):
        path.write_text(rendered_md, encoding="utf-8")

    total = len(results)
    passed = payload["passed"]
    failed = payload["failed"]
    print("")
    print(f"Result: {passed}/{total} passed, {failed} failed")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
