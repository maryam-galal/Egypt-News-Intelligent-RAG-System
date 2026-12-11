"""Probe every date preset exposed by the chat UI against the live API.

The probe uses a question with no indexed evidence so it completes quickly and
never triggers generation or YouTube discovery.  Each request runs in a fresh
conversation to avoid the four-question conversation limit.

Usage:
    py -3 scripts/date_preset_probe.py
"""
from __future__ import annotations

import json
import time

import requests

BASE = "http://127.0.0.1:8000"
QUESTION = "ما تفاصيل حريق مستودع في قرية نائية بالفيوم اليوم؟"

CASES = [
    {"preset": "all"},
    {"preset": "last_24h"},
    {"preset": "last_7d"},
    {"preset": "last_30d"},
    {"preset": "today"},
    {"preset": "yesterday"},
    {
        "preset": "specific",
        "date_from": "2026-12-03",
        "date_to": "2026-12-03",
    },
    {
        "preset": "custom",
        "date_from": "2026-12-03",
        "date_to": "2026-12-05",
    },
]


def main() -> None:
    failures = 0
    print("DATE_PRESET_PROBE")
    for case in CASES:
        conversation = requests.post(
            BASE + "/api/rag/conversations", timeout=30
        ).json()["conversation_id"]
        payload = {
            "question": QUESTION,
            "source_types": ["newspaper"],
            "top_k": 1,
            "conversation_id": conversation,
            "date_preset": case["preset"],
        }
        if "date_from" in case:
            payload["date_from"] = case["date_from"]
            payload["date_to"] = case["date_to"]

        started = time.perf_counter()
        response = requests.post(
            BASE + "/api/rag/ask", json=payload, timeout=180
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        body = response.json() if response.content else {}
        window = body.get("date_window") or {}

        checks = {
            "http_200": response.status_code == 200,
            "window_preset": window.get("preset") == case["preset"],
            "label_present": bool(window.get("label_ar")),
            "no_generation": not body.get("sources"),
        }
        if case["preset"] == "all":
            checks["unbounded"] = (
                window.get("published_after") is None
                and window.get("published_before") is None
            )
        else:
            checks["bounded"] = bool(
                window.get("published_after")
                and window.get("published_before")
            )
            checks["utc_suffix"] = str(
                window.get("published_after") or ""
            ).endswith("Z") and str(
                window.get("published_before") or ""
            ).endswith("Z")

        passed = all(checks.values())
        if not passed:
            failures += 1
        print(
            json.dumps(
                {
                    "preset": case["preset"],
                    "status": response.status_code,
                    "elapsed_ms": elapsed_ms,
                    "date_window": window,
                    "approval_required": body.get("approval_required"),
                    "sources": len(body.get("sources") or []),
                    "checks": checks,
                    "passed": passed,
                },
                ensure_ascii=False,
            )
        )

    print("RESULT", f"{len(CASES) - failures}/{len(CASES)} passed")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
