"""Security audit for the Egypt News RAG API.

Read-only checks plus bounded validation probes. No YouTube discovery,
acquisition, transcription, or external API calls are performed.

Usage:
    py -3 scripts/security_audit.py
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg2
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_URL = "http://127.0.0.1:8000"
OUT_DIR = ROOT / "logs"
ALLOWED_ORIGIN = "http://127.0.0.1:8000"


def request(method: str, path: str, **kwargs: Any) -> requests.Response:
    return requests.request(method, BASE_URL + path, timeout=120, **kwargs)


def create_conversation() -> requests.Response:
    return request("POST", "/api/rag/conversations")


def ask(question: str, **overrides: Any) -> requests.Response:
    created = create_conversation()
    conversation_id = created.json().get("conversation_id") if created.status_code == 201 else None
    payload = {"question": question, "top_k": 3, "conversation_id": conversation_id}
    payload.update(overrides)
    return request("POST", "/api/rag/ask", json=payload)


def check(checks: list[dict[str, Any]], name: str, ok: bool, detail: Any = "") -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": str(detail)[:1000]})


def db_scalar(sql: str) -> Any:
    from src.db_loader import get_db_config

    conn = psycopg2.connect(**get_db_config(), connect_timeout=10)
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            row = cur.fetchone()
        return row[0] if row else None
    finally:
        conn.close()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []
    started_at = datetime.now().astimezone()

    # 1. Security headers and CSP.
    root = request("GET", "/")
    headers = {key.lower(): value for key, value in root.headers.items()}
    check(checks, "root_http_200", root.status_code == 200, root.status_code)
    check(checks, "csp_default_src_self", "default-src 'self'" in headers.get("content-security-policy", ""), headers.get("content-security-policy"))
    check(checks, "csp_frame_ancestors_none", "frame-ancestors 'none'" in headers.get("content-security-policy", ""), headers.get("content-security-policy"))
    check(checks, "nosniff", headers.get("x-content-type-options") == "nosniff", headers.get("x-content-type-options"))
    check(checks, "frame_deny", headers.get("x-frame-options") == "DENY", headers.get("x-frame-options"))
    check(checks, "referrer_policy", bool(headers.get("referrer-policy")), headers.get("referrer-policy"))
    check(checks, "permissions_policy", "camera=()" in headers.get("permissions-policy", ""), headers.get("permissions-policy"))

    # 2. CORS and CSRF origin handling.
    allowed_preflight = request(
        "OPTIONS",
        "/api/rag/ask",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    evil_preflight = request(
        "OPTIONS",
        "/api/rag/ask",
        headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    allowed_acao = allowed_preflight.headers.get("access-control-allow-origin")
    evil_acao = evil_preflight.headers.get("access-control-allow-origin")
    check(checks, "allowed_preflight_200", allowed_preflight.status_code == 200, allowed_preflight.status_code)
    check(checks, "allowed_origin_echoed", allowed_acao == ALLOWED_ORIGIN, allowed_acao)
    check(checks, "evil_preflight_rejected", evil_preflight.status_code in {400, 403}, evil_preflight.status_code)
    check(checks, "evil_origin_not_allowed", evil_acao not in {ALLOWED_ORIGIN, "*"}, evil_acao)

    evil_post = request("POST", "/api/rag/conversations", headers={"Origin": "http://evil.example"})
    same_post = request("POST", "/api/rag/conversations", headers={"Origin": ALLOWED_ORIGIN})
    no_origin_post = request("POST", "/api/rag/conversations")
    check(checks, "evil_origin_post_403", evil_post.status_code == 403, evil_post.status_code)
    check(checks, "same_origin_post_201", same_post.status_code == 201, same_post.status_code)
    check(checks, "non_browser_client_still_allowed", no_origin_post.status_code == 201, no_origin_post.status_code)

    # 3. Request validation.
    overlong = ask("س" * 2001)
    top_k_low = ask("ما عدد الأخبار السياسية؟", source_types=["newspaper"], top_k=0)
    top_k_high = ask("ما عدد الأخبار السياسية؟", source_types=["newspaper"], top_k=11)
    reversed_range = ask(
        "ما أخبار غزة؟",
        date_preset="custom",
        date_from="2026-12-05",
        date_to="2026-12-01",
    )
    future_date = ask(
        "ما أخبار غزة؟",
        date_preset="specific",
        date_from="2027-01-01",
        date_to="2027-01-01",
    )
    check(checks, "overlong_question_422", overlong.status_code == 422, overlong.status_code)
    check(checks, "top_k_zero_422", top_k_low.status_code == 422, top_k_low.status_code)
    check(checks, "top_k_eleven_422", top_k_high.status_code == 422, top_k_high.status_code)
    check(checks, "reversed_range_422", reversed_range.status_code == 422, reversed_range.text[:300])
    check(checks, "future_date_422", future_date.status_code == 422, future_date.text[:300])
    check(
        checks,
        "reversed_range_arabic_message",
        "تاريخ" in reversed_range.text or "النطاق" in reversed_range.text,
        reversed_range.text[:300],
    )

    # 4. SQL injection probe.
    injection = ask("'; DROP TABLE analyzed_articles; --", source_types=["newspaper"])
    table_count = int(db_scalar("SELECT COUNT(*) FROM analyzed_articles") or 0)
    check(checks, "sql_injection_http_200", injection.status_code == 200, injection.status_code)
    check(checks, "sql_injection_table_intact", table_count > 0, table_count)
    check(checks, "sql_injection_no_stack_trace", "psycopg2" not in injection.text.lower() and "syntax error" not in injection.text.lower(), injection.text[:300])

    # 5. Filesystem path redaction and secret absence.
    acquisition = request("GET", "/api/youtube/acquisition?limit=5")
    acquisition_text = acquisition.text
    check(checks, "acquisition_http_200", acquisition.status_code == 200, acquisition.status_code)
    check(checks, "no_audio_path_key", "audio_path" not in acquisition_text, acquisition_text[:200])
    check(checks, "no_audio_source_key", "audio_source" not in acquisition_text, acquisition_text[:200])
    check(checks, "no_windows_drive_path", "E:\\" not in acquisition_text and "E:\\\\" not in acquisition_text, acquisition_text[:200])
    check(checks, "audio_retained_flag_present", "audio_retained" in acquisition_text, acquisition_text[:200])

    for path in ("/.env", "/static/.env", "/static/%2e%2e%2f.env", "/static/%2e%2e%2f%2e%2e%2f.env"):
        probe = request("GET", path)
        check(checks, f"secret_file_not_served_{path}", probe.status_code != 200, probe.status_code)
        check(checks, f"secret_file_no_content_{path}", "GOLD_DB_PASSWORD" not in probe.text and "COHERE_API_KEY" not in probe.text, probe.text[:120])

    # 6. Conversation and idempotency limits.
    created = create_conversation()
    conversation_id = created.json().get("conversation_id") if created.status_code == 201 else None
    statuses = []
    for _ in range(4):
        response = request(
            "POST",
            "/api/rag/ask",
            json={
                "question": "ما عدد الأخبار السياسية؟",
                "conversation_id": conversation_id,
                "source_types": ["newspaper"],
                "top_k": 1,
            },
        )
        statuses.append(response.status_code)
    fifth = request(
        "POST",
        "/api/rag/ask",
        json={
            "question": "ما عدد الأخبار السياسية؟",
            "conversation_id": conversation_id,
            "source_types": ["newspaper"],
            "top_k": 1,
        },
    )
    check(checks, "conversation_first_four_200", statuses == [200, 200, 200, 200], statuses)
    check(checks, "conversation_fifth_429", fifth.status_code == 429, fifth.status_code)
    check(checks, "conversation_limit_arabic", "الأسئلة" in fifth.text or "محادثة جديدة" in fifth.text, fifth.text[:300])

    # 7. Unknown approval tokens.
    unknown = "unknown-" + uuid.uuid4().hex + uuid.uuid4().hex
    approve = request("POST", "/api/rag/discovery/approve", json={"token": unknown})
    decline = request("POST", "/api/rag/discovery/decline", json={"token": unknown})
    status = request("GET", f"/api/rag/discovery/status?token={unknown}")
    check(checks, "unknown_approve_404", approve.status_code == 404, approve.status_code)
    check(checks, "unknown_decline_404", decline.status_code == 404, decline.status_code)
    check(checks, "unknown_status_404", status.status_code == 404, status.status_code)

    # 8. Bounded acquisition parameters are validated before any external call.
    too_many_retries = request(
        "POST",
        "/api/youtube/acquisition/dQw4w9WgXcQ/acquire?max_retries=99",
    )
    check(
        checks,
        "acquisition_max_retries_99_rejected",
        too_many_retries.status_code == 422,
        too_many_retries.status_code,
    )

    finished_at = datetime.now().astimezone()
    passed = sum(1 for item in checks if item["ok"])
    failed = len(checks) - passed
    payload = {
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "base_url": BASE_URL,
        "total": len(checks),
        "passed": passed,
        "failed": failed,
        "checks": checks,
    }
    stamp = finished_at.strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"security_audit_{stamp}.json"
    md_path = OUT_DIR / f"security_audit_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "security_audit_latest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# تقرير فحص الأمان",
        "",
        f"- بدأ: {payload['started_at']}",
        f"- انتهى: {payload['finished_at']}",
        f"- الناجح: {passed}",
        f"- الفاشل: {failed}",
        "",
        "| الفحص | النتيجة | التفصيل |",
        "|---|---:|---|",
    ]
    for item in checks:
        lines.append(f"| {item['name']} | {'ناجح' if item['ok'] else 'فاشل'} | {item['detail'][:300]} |")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    (OUT_DIR / "security_audit_latest.md").write_text("\n".join(lines), encoding="utf-8")

    for item in checks:
        print(f"[{'PASS' if item['ok'] else 'FAIL'}] {item['name']}: {item['detail'][:200]}")
    print(f"Result: {passed}/{len(checks)} passed, {failed} failed")
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
