"""Live headless-Chrome check for the RAG discovery approval card.

It asks a question that needs on-demand discovery, inspects the Arabic RTL
approval controls, approves the persisted request, and waits for the
indexing -> retrieval -> answer continuation.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ui_rag_verify import CDP, CHROME, OUT, wait_http  # noqa: E402

PROFILE = Path(os.environ["TEMP"]) / "chrome-rag-approval-check"
DEBUG_PORT = 9225
BASE = "http://127.0.0.1:8000/"
QUESTION = "ما حالة الطقس في أسوان اليوم؟"


def evaluate(cdp: CDP, expression: str):
    return cdp.evaluate(expression)


def wait_for(cdp: CDP, expression: str, timeout: float, interval: float = 0.5):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = evaluate(cdp, expression)
        if last:
            return last
        time.sleep(interval)
    return last


def approval_snapshot(cdp: CDP) -> dict:
    return evaluate(
        cdp,
        """
        (() => {
          const card = document.querySelector('.rag-discovery-approval');
          if (!card) return null;
          const rect = (node) => {
            const r = node.getBoundingClientRect();
            return {x: Math.round(r.x), y: Math.round(r.y), width: Math.round(r.width), height: Math.round(r.height), left: Math.round(r.left), right: Math.round(r.right), bottom: Math.round(r.bottom)};
          };
          const buttons = [...card.querySelectorAll('button')];
          const actions = card.querySelector('.rag-discovery-approval-actions');
          const bubble = card.closest('.rag-msg-bot')?.querySelector('.rag-bubble');
          let gap = null;
          let verticalGap = null;
          if (buttons.length === 2) {
            const a = buttons[0].getBoundingClientRect();
            const b = buttons[1].getBoundingClientRect();
            gap = Math.round(Math.max(0, b.left - a.right, a.left - b.right));
            verticalGap = Math.round(Math.max(0, b.top - a.bottom, a.top - b.bottom));
          }
          return {
            heading: bubble ? bubble.textContent.trim().slice(0, 260) : '',
            body: card.querySelector('.rag-discovery-approval-body')?.textContent.trim() || '',
            status: card.querySelector('.rag-discovery-approval-status')?.textContent.trim() || '',
            cardDir: getComputedStyle(card).direction,
            cardLang: card.lang,
            actionsDir: actions ? getComputedStyle(actions).direction : '',
            actionsAria: actions ? actions.getAttribute('aria-label') : '',
            gap,
            verticalGap,
            buttons: buttons.map((button) => ({
              text: button.textContent.trim(),
              aria: button.getAttribute('aria-label'),
              title: button.title,
              dir: getComputedStyle(button).direction,
              fontSize: getComputedStyle(button).fontSize,
              background: getComputedStyle(button).backgroundColor,
              color: getComputedStyle(button).color,
              rect: rect(button),
            })),
          };
        })()
        """,
    )


def final_snapshot(cdp: CDP) -> dict:
    return evaluate(
        cdp,
        """
        (() => {
          const card = document.querySelector('.rag-discovery-approval');
          const bots = [...document.querySelectorAll('#rag-messages .rag-msg-bot')];
          const last = bots[bots.length - 1];
          const sources = [...document.querySelectorAll('#rag-messages .rag-source-item')];
          return {
            status: card ? card.querySelector('.rag-discovery-approval-status')?.textContent.trim() : '',
            done: card ? card.classList.contains('rag-discovery-approval-done') : false,
            error: card ? card.classList.contains('rag-discovery-approval-error') : false,
            botCount: bots.length,
            bubbles: bots
              .map((node) => (node.querySelector('.rag-bubble')?.textContent || '').trim())
              .filter(Boolean),
            answer: last ? (last.querySelector('.rag-bubble')?.textContent || '').trim().slice(0, 1400) : '',
            sourceCount: sources.length,
            hrefs: sources.map((node) => node.getAttribute('href')).filter(Boolean),
            youtubeCitations: document.querySelectorAll('#rag-messages .rag-youtube-citation').length,
          };
        })()
        """,
    )


def main() -> int:
    if not CHROME.exists():
        raise SystemExit(f"Chrome not found at {CHROME}")
    if PROFILE.exists():
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(PROFILE)], check=False)
    process = subprocess.Popen(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            f"--remote-debugging-port={DEBUG_PORT}",
            f"--user-data-dir={PROFILE}",
            "--window-size=1440,1400",
            BASE,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    report: dict = {"question": QUESTION, "checks": {}, "before": None, "after": None}
    try:
        wait_http(f"http://127.0.0.1:{DEBUG_PORT}/json/version")
        tabs = wait_http(f"http://127.0.0.1:{DEBUG_PORT}/json/list")
        page = next(tab for tab in tabs if tab.get("type") == "page")
        cdp = CDP(page["webSocketDebuggerUrl"])
        cdp.command("Page.enable")
        cdp.command("Runtime.enable")
        cdp.command("Page.navigate", {"url": BASE})

        wait_for(cdp, "document.readyState === 'complete' && !!document.getElementById('rag-fab')", 30)
        evaluate(cdp, "document.getElementById('rag-fab').click()")
        time.sleep(1.0)
        evaluate(
            cdp,
            """
            (() => {
              const input = document.getElementById('rag-input');
              const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
              setter.call(input, %s);
              input.dispatchEvent(new Event('input', {bubbles: true}));
              input.dispatchEvent(new Event('change', {bubbles: true}));
            })()
            """
            % json.dumps(QUESTION, ensure_ascii=False),
        )
        time.sleep(0.3)
        evaluate(cdp, "document.getElementById('rag-form').requestSubmit()")

        card = wait_for(cdp, "!!document.querySelector('.rag-discovery-approval')", 180)
        if not card:
            report["error"] = "approval card did not appear"
            report["after"] = final_snapshot(cdp)
            return 1

        before = approval_snapshot(cdp)
        report["before"] = before
        buttons = before.get("buttons") or []
        texts = [button.get("text") for button in buttons]
        checks = {
            "two_separate_buttons": len(buttons) == 2,
            "approve_button_readable": any("أوافق" in (text or "") for text in texts),
            "decline_button_readable": any("لا أوافق" in (text or "") for text in texts),
            "buttons_not_concatenated": len(set(texts)) == 2 and all(len(text or "") >= 10 for text in texts),
            "rtl_card": before.get("cardDir") == "rtl" and before.get("cardLang") == "ar",
            "rtl_actions": before.get("actionsDir") == "rtl",
            "arabic_group_label": "موافقة" in (before.get("actionsAria") or ""),
            "buttons_have_gap": max(before.get("gap") or 0, before.get("verticalGap") or 0) >= 8,
            "buttons_large_enough": all(
                (button.get("rect") or {}).get("height", 0) >= 36
                and (button.get("rect") or {}).get("width", 0) >= 140
                for button in buttons
            ),
            "heading_requests_consent": "موافقة مطلوبة" in (before.get("heading") or ""),
            "message_names_sources": any(
                source in (before.get("body") or "") for source in ("صحفية", "يوتيوب", "المصادر")
            ),
            "buttons_have_aria": all(bool(button.get("aria")) for button in buttons),
        }
        report["checks"] = checks

        shot = cdp.command("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        (OUT / "ui_approval_before.png").write_bytes(base64.b64decode(shot["data"]))

        evaluate(cdp, "document.querySelector('.rag-discovery-approve').click()")
        time.sleep(2)
        completion = wait_for(
            cdp,
            "(() => { const card = document.querySelector('.rag-discovery-approval'); return !!card && (card.classList.contains('rag-discovery-approval-done') || card.classList.contains('rag-discovery-approval-error')); })()",
            600,
            interval=1.0,
        )
        if not completion:
            report["error"] = "approval did not finish within 600 seconds"
        else:
            time.sleep(1.0)
        report["after"] = final_snapshot(cdp)
        after = report["after"] or {}
        bubbles = after.get("bubbles") or []
        report["checks"].update(
            {
                "approval_completed": bool(after.get("done")),
                "answer_returned": any(len(bubble) > 80 for bubble in bubbles),
                "honest_answer_visible": any(
                    marker in bubble
                    for bubble in bubbles
                    for marker in ("لم أجد دليل", "لم أجد دليلًا", "لم تتوفر تغطية", "عذرًا")
                ),
                "no_stale_processing_status": "جارٍ" not in (after.get("status") or ""),
                "no_error_state": not bool(after.get("error")),
            }
        )
        shot = cdp.command("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        (OUT / "ui_approval_after.png").write_bytes(base64.b64decode(shot["data"]))
        return 0 if all(report["checks"].values()) else 2
    finally:
        try:
            cdp.ws.close()  # type: ignore[name-defined]
        except Exception:
            pass
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(PROFILE)], check=False)
        (OUT / "ui_approval_verify.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
