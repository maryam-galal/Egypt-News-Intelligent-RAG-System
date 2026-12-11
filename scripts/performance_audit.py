"""Cold performance audit for the Egypt News RAG API.

Restart the backend immediately before running this script so the in-memory
5-minute response cache is empty. Every case uses a fresh conversation and a
distinct question, and each is executed once.

The script records:
- wall-clock latency measured with ``time.perf_counter()`` around the HTTP call;
- server-side stage timings produced by the application;
- streaming time-to-first-token and total stream duration.

Usage:
    py -3 scripts/performance_audit.py
"""
from __future__ import annotations

import json
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8000"
OUT_DIR = ROOT / "logs"

CASES: list[dict[str, Any]] = [
    {
        "id": "P01",
        "label": "deterministic_count",
        "question": "ما عدد الأخبار السياسية؟",
        "payload": {"source_types": ["newspaper"], "top_k": 1},
    },
    {
        "id": "P02",
        "label": "newspaper_generation",
        "question": "ما تفاصيل قيد أسهم سبارك في البورصة؟",
        "payload": {"source_types": ["newspaper"], "top_k": 3},
    },
    {
        "id": "P03",
        "label": "newspaper_generation_2",
        "question": "ما تفاصيل مناورات كليوباترا البحرية؟",
        "payload": {"source_types": ["newspaper"], "top_k": 3},
    },
    {
        "id": "P04",
        "label": "youtube_generation",
        "question": "ما تفاصيل حريق الوراق؟",
        "payload": {"source_types": ["youtube"], "top_k": 3},
    },
    {
        "id": "P05",
        "label": "youtube_generation_2",
        "question": "ما الذي حدث في الإسكندرية بسبب الأمطار الغزيرة؟",
        "payload": {"source_types": ["youtube"], "top_k": 3},
    },
    {
        "id": "P06",
        "label": "youtube_generation_3",
        "question": "ما أخبار خيام غزة؟",
        "payload": {"source_types": ["youtube"], "top_k": 3},
    },
    {
        "id": "P07",
        "label": "consent_required",
        "question": "ما حالة الطقس في أسوان اليوم؟",
        "payload": {"top_k": 3},
    },
    {
        "id": "P08",
        "label": "date_bounded_youtube",
        "question": "ما أخبار غزة في 3 ديسمبر 2026؟",
        "payload": {"source_types": ["youtube"], "top_k": 3},
    },
    {
        "id": "P09",
        "label": "date_bounded_no_evidence",
        "question": "سيول الإسكندرية",
        "payload": {
            "source_types": ["youtube"],
            "top_k": 3,
            "date_preset": "specific",
            "date_from": "2026-12-05",
            "date_to": "2026-12-05",
        },
    },
    {
        "id": "P10",
        "label": "out_of_domain",
        "question": "ما عاصمة فرنسا؟",
        "payload": {"source_types": ["newspaper"], "top_k": 3},
    },
]

STREAM_CASE = {
    "id": "P11",
    "label": "streaming_first_token",
    "question": "ما الذي حدث في حريق الوراق؟",
    "payload": {"source_types": ["youtube"], "top_k": 3},
}


def create_conversation() -> str:
    response = requests.post(f"{BASE_URL}/api/rag/conversations", timeout=30)
    response.raise_for_status()
    return response.json()["conversation_id"]


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    conversation_id = create_conversation()
    payload = {
        "question": case["question"],
        "conversation_id": conversation_id,
    }
    payload.update(case["payload"])
    started = time.perf_counter()
    response = requests.post(f"{BASE_URL}/api/rag/ask", json=payload, timeout=300)
    wall_ms = (time.perf_counter() - started) * 1000
    try:
        body = response.json()
    except ValueError:
        body = {}
    sources = body.get("sources") or []
    return {
        "id": case["id"],
        "label": case["label"],
        "question": case["question"],
        "http_status": response.status_code,
        "wall_ms": round(wall_ms, 2),
        "timings": body.get("timings"),
        "approval_required": body.get("approval_required"),
        "source_count": len(sources),
        "source_types": sorted({source.get("source_type") for source in sources}),
        "answer_chars": len(str(body.get("answer") or "")),
        "date_window": body.get("date_window"),
        "evidence_reason": (body.get("evidence_assessment") or {}).get("reason"),
    }


def run_stream_case(case: dict[str, Any]) -> dict[str, Any]:
    conversation_id = create_conversation()
    payload = {
        "question": case["question"],
        "conversation_id": conversation_id,
    }
    payload.update(case["payload"])
    started = time.perf_counter()
    first_token_ms: float | None = None
    token_events = 0
    event_types: list[str] = []
    final: dict[str, Any] = {}
    with requests.post(
        f"{BASE_URL}/api/rag/ask/stream",
        json=payload,
        timeout=300,
        stream=True,
    ) as response:
        response.encoding = "utf-8"
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            event_type = event.get("type")
            event_types.append(event_type)
            if event_type == "token":
                token_events += 1
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - started) * 1000
            elif event_type == "final":
                final = event
            elif event_type == "done":
                break
    total_ms = (time.perf_counter() - started) * 1000
    return {
        "id": case["id"],
        "label": case["label"],
        "question": case["question"],
        "http_status": response.status_code,
        "wall_ms": round(total_ms, 2),
        "first_token_ms": round(first_token_ms, 2) if first_token_ms is not None else None,
        "token_events": token_events,
        "event_types": event_types,
        "timings": final.get("timings"),
        "source_count": len(final.get("sources") or []),
        "approval_required": final.get("approval_required"),
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    server_rows = [row for row in rows if (row.get("timings") or {}).get("total_ms")]
    summary: dict[str, Any] = {
        "cases": len(rows),
        "cases_with_server_timings": len(server_rows),
    }
    for key in ("total_ms", "routing_ms", "retrieval_first_ms", "evidence_assessment_ms", "generation_ms"):
        values = [float((row.get("timings") or {}).get(key) or 0.0) for row in server_rows]
        summary[key] = {
            "median": round(statistics.median(values), 1) if values else 0.0,
            "p95": round(percentile(values, 95), 1),
            "max": round(max(values), 1) if values else 0.0,
        }
    wall_values = [float(row["wall_ms"]) for row in rows]
    summary["wall_ms"] = {
        "median": round(statistics.median(wall_values), 1) if wall_values else 0.0,
        "p95": round(percentile(wall_values, 95), 1),
        "max": round(max(wall_values), 1) if wall_values else 0.0,
    }
    return summary


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# تقرير قياس الأداء البارد",
        "",
        f"- وقت التنفيذ: {payload['ran_at']}",
        f"- العنوان: {payload['base_url']}",
        "- أُعيد تشغيل الخادم قبل القياس لتفريغ ذاكرة التخزين المؤقت.",
        "- زمن الجدار مقاس بـ `time.perf_counter()` حول طلب HTTP.",
        "- الأزمنة الداخلية من حقول `timings` التي ينتجها الخادم.",
        "",
        "## ملخص",
        "",
        "| المقياس | الوسيط (مللي ثانية) | المئين 95 | الأقصى |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (
        ("total_ms", "إجمالي الخادم"),
        ("routing_ms", "التوجيه"),
        ("retrieval_first_ms", "الاسترجاع الأول"),
        ("evidence_assessment_ms", "تقييم الأدلة"),
        ("generation_ms", "التوليد"),
        ("wall_ms", "زمن الجدار"),
    ):
        stats = payload["summary"][key]
        lines.append(f"| {label} | {stats['median']} | {stats['p95']} | {stats['max']} |")
    lines.extend(
        [
            "",
            "## الحالات",
            "",
            "| الحالة | النوع | HTTP | زمن الجدار | إجمالي الخادم | التوجيه | الاسترجاع | التوليد | المصادر |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["cases"]:
        timings = row.get("timings") or {}
        lines.append(
            "| {id} | {label} | {status} | {wall} | {total} | {routing} | {retrieval} | {generation} | {sources} |".format(
                id=row["id"],
                label=row["label"],
                status=row["http_status"],
                wall=row["wall_ms"],
                total=timings.get("total_ms", "—"),
                routing=timings.get("routing_ms", "—"),
                retrieval=timings.get("retrieval_first_ms", "—"),
                generation=timings.get("generation_ms", "—"),
                sources=row.get("source_count", "—"),
            )
        )
    stream = payload.get("stream") or {}
    lines.extend(
        [
            "",
            "## البث المباشر",
            "",
            f"- الحالة: `{stream.get('id')}`",
            f"- زمن أول رمز: {stream.get('first_token_ms')} مللي ثانية",
            f"- إجمالي البث: {stream.get('wall_ms')} مللي ثانية",
            f"- عدد أحداث الرموز: {stream.get('token_events')}",
            f"- أنواع الأحداث: {', '.join(stream.get('event_types') or [])}",
            "",
            "## ملاحظات",
            "",
            "- هذه قياسات بيئة محلية واحدة، وليست نتيجة معيارية عامة أو شهادة أداء.",
            "- زمن التوليد يعتمد على نموذج `qwen2.5:3b` المحلي وحالة الجهاز.",
            "- الحالات التي لا تحتاج توليدًا تعرض `generation_ms = 0`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().astimezone()
    rows = [run_case(case) for case in CASES]
    stream = run_stream_case(STREAM_CASE)
    finished_at = datetime.now().astimezone()
    summary = summarize(rows)
    summary["stream_first_token_ms"] = stream.get("first_token_ms")
    summary["stream_wall_ms"] = stream.get("wall_ms")
    payload = {
        "ran_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "base_url": BASE_URL,
        "summary": summary,
        "cases": rows,
        "stream": stream,
    }
    stamp = finished_at.strftime("%Y%m%d_%H%M%S")
    json_path = OUT_DIR / f"performance_audit_{stamp}.json"
    md_path = OUT_DIR / f"performance_audit_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    (OUT_DIR / "performance_audit_latest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "performance_audit_latest.md").write_text(render_markdown(payload), encoding="utf-8")

    print(f"Cold performance audit against {BASE_URL}")
    for row in rows:
        timings = row.get("timings") or {}
        print(
            f"[{row['http_status']}] {row['id']} {row['label']}: "
            f"wall={row['wall_ms']} ms server={timings.get('total_ms')} ms "
            f"generation={timings.get('generation_ms')} ms sources={row['source_count']}"
        )
    print(
        f"[{stream['http_status']}] {stream['id']} {stream['label']}: "
        f"ttft={stream['first_token_ms']} ms total={stream['wall_ms']} ms "
        f"tokens={stream['token_events']}"
    )
    print(f"JSON: {json_path}")
    print(f"Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
