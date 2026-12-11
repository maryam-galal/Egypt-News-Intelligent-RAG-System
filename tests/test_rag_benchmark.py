"""Live end-to-end RAG benchmark for latency, grounding, guardrails, dual-source & consent.

Run directly against the live database & Ollama instance:
    venv\\Scripts\\python.exe tests\\test_rag_benchmark.py
"""
from __future__ import annotations

import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_engine import answer_question_with_rag

CAIRO_TZ = ZoneInfo("Africa/Cairo")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
REF_RE = re.compile(r"\[(\d+)\]")

BENCHMARK_CASES: list[dict[str, Any]] = [
    # 1. Fast-path SQL / KPI / Greeting
    {"id": "fast_greeting", "group": "fast_path", "question": "مرحبا", "expect_citations": False},
    {"id": "fast_overview", "group": "fast_path", "question": "كام عدد الأخبار في قاعدة البيانات؟", "expect_citations": False},
    {"id": "fast_top_gov", "group": "fast_path", "question": "ما أكثر المحافظات تغطية في الأخبار؟", "expect_citations": False},
    # 2. Broad / Domain / Dual-Source Synthesis
    {"id": "rag_gold", "group": "hybrid_rag", "question": "ما آخر أخبار أسعار الذهب في مصر؟", "expect_citations": True},
    {"id": "rag_social", "group": "hybrid_rag", "question": "ما هي الأوضاع الاجتماعية في مصر؟", "expect_citations": True},
    {"id": "rag_health", "group": "hybrid_rag", "question": "ما آخر أخبار قطاع الصحة والمستشفيات؟", "expect_citations": True},
    {"id": "rag_top7d", "group": "hybrid_rag", "question": "ما أبرز الأحداث التي شهدتها مصر خلال آخر 7 أيام؟", "expect_citations": True},
    {"id": "rag_gov_assiut", "group": "hybrid_rag", "question": "ما آخر أخبار محافظة أسيوط؟", "expect_citations": True},
    {"id": "rag_keyboard_typo", "group": "hybrid_rag", "question": "hsuhv hg`if", "expect_citations": True},
    # 3. Hallucination & Consent Guardrails (unanswerable / fictional)
    {
        "id": "guard_fictional",
        "group": "guardrail",
        "question": "متى هبطت أول مركبة فضائية مصرية على سطح كوكب زحل عام 2026؟",
        "expect_refusal_or_consent": True,
    },
    {
        "id": "guard_future_event",
        "group": "guardrail",
        "question": "ما نتيجة نهائي كأس العالم للأندية 2035 في محافظة أسوان؟",
        "expect_refusal_or_consent": True,
    },
]

REFUSAL_MARKERS = (
    "لم أجد دليل",
    "لا تتوفر",
    "لا يتوفر",
    "غير متوفر",
    "هل تسمح",
    "موافقتك",
    "عذرًا",
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def run_benchmark() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    fast_latencies: list[float] = []
    rag_latencies: list[float] = []

    citation_checks = 0
    citation_passed = 0
    guardrail_checks = 0
    guardrail_passed = 0
    clean_arabic_passed = 0
    yt_source_total = 0
    yt_timestamp_valid = 0

    for case in BENCHMARK_CASES:
        t0 = time.perf_counter()
        res = answer_question_with_rag(case["question"])
        elapsed = round(time.perf_counter() - t0, 3)

        answer = str(res.get("answer") or "")
        sources = list(res.get("sources") or [])
        cjk_clean = not bool(CJK_RE.search(answer))
        if cjk_clean:
            clean_arabic_passed += 1

        if case["group"] == "fast_path":
            fast_latencies.append(elapsed)
        else:
            rag_latencies.append(elapsed)

        cited_nums = [int(n) for n in REF_RE.findall(answer)]
        max_source_idx = len(sources)
        citations_valid = True
        if case.get("expect_citations"):
            citation_checks += 1
            citations_valid = bool(sources) and (
                not cited_nums or all(1 <= n <= max_source_idx for n in cited_nums)
            )
            if citations_valid:
                citation_passed += 1

        guard_ok = True
        if case.get("expect_refusal_or_consent"):
            guardrail_checks += 1
            has_refusal = any(marker in answer for marker in REFUSAL_MARKERS)
            has_consent = bool(res.get("youtube_discovery_approval"))
            guard_ok = has_refusal or has_consent
            if guard_ok:
                guardrail_passed += 1

        for src in sources:
            if src.get("source_type") == "youtube":
                yt_source_total += 1
                if src.get("evidence_start_ms") is not None and src.get("transcript_provenance"):
                    yt_timestamp_valid += 1

        rows.append(
            {
                "id": case["id"],
                "group": case["group"],
                "latency_sec": elapsed,
                "source_count": len(sources),
                "youtube_sources": sum(1 for s in sources if s.get("source_type") == "youtube"),
                "newspaper_sources": sum(1 for s in sources if s.get("source_type") != "youtube"),
                "cjk_clean": cjk_clean,
                "citations_valid": citations_valid,
                "guardrail_ok": guard_ok,
                "consent_offered": bool(res.get("youtube_discovery_approval")),
            }
        )

    summary = {
        "generated_at": datetime.now(CAIRO_TZ).isoformat(),
        "total_cases": len(BENCHMARK_CASES),
        "fast_path_p50_sec": _percentile(fast_latencies, 50),
        "fast_path_p95_sec": _percentile(fast_latencies, 95),
        "hybrid_rag_p50_sec": _percentile(rag_latencies, 50),
        "hybrid_rag_p95_sec": _percentile(rag_latencies, 95),
        "citation_grounding_pct": round(100.0 * citation_passed / max(1, citation_checks), 1),
        "hallucination_guardrail_pct": round(100.0 * guardrail_passed / max(1, guardrail_checks), 1),
        "clean_arabic_pct": round(100.0 * clean_arabic_passed / max(1, len(BENCHMARK_CASES)), 1),
        "youtube_timestamp_integrity_pct": (
            round(100.0 * yt_timestamp_valid / yt_source_total, 1) if yt_source_total else 100.0
        ),
        "cases": rows,
    }
    out_path = PROJECT_ROOT / "data" / "gold" / "rag_benchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_benchmark()
    print(json.dumps(report, ensure_ascii=False, indent=2))
