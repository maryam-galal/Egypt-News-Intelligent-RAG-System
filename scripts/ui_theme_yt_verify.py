"""Headless Chrome verification for themes, YouTube operations centre, RTL and chat date controls."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from ui_rag_verify import CDP, wait_http, WebSocket  # noqa: E402

CHROME = Path(os.environ["LOCALAPPDATA"]) / "Google" / "Chrome" / "Application" / "chrome.exe"
OUT = Path(__file__).resolve().parent.parent / "logs" / "ui"
OUT.mkdir(parents=True, exist_ok=True)
PROFILE = Path(os.environ["TEMP"]) / "chrome-theme-yt-check"
DEBUG_PORT = 9231
BASE = "http://127.0.0.1:8000/"

results: dict = {"steps": [], "errors": []}


def record(name, value):
    results["steps"].append({"name": name, "value": value})
    print(name, json.dumps(value, ensure_ascii=False)[:1200])


def main() -> None:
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
            "--window-size=1440,1500",
            BASE,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_http(f"http://127.0.0.1:{DEBUG_PORT}/json/version")
        tabs = wait_http(f"http://127.0.0.1:{DEBUG_PORT}/json/list")
        page = next(tab for tab in tabs if tab.get("type") == "page")
        cdp = CDP(page["webSocketDebuggerUrl"])
        cdp.command("Page.enable")
        cdp.command("Runtime.enable")
        cdp.command("Log.enable")
        cdp.command(
            "Page.addScriptToEvaluateOnNewDocument",
            {
                "source": """
                window.__uiErrors = [];
                window.addEventListener('error', function (e) {
                  window.__uiErrors.push({type: 'error', message: String(e.message), source: String(e.filename)});
                });
                window.addEventListener('unhandledrejection', function (e) {
                  window.__uiErrors.push({type: 'rejection', message: String(e.reason)});
                });
                """
            },
        )
        cdp.command("Page.navigate", {"url": BASE})
        deadline = time.time() + 40
        while time.time() < deadline:
            if cdp.evaluate("document.readyState === 'complete' && !!document.getElementById('btn-toggle-theme')"):
                break
            time.sleep(0.25)
        time.sleep(2.5)

        base_state = cdp.evaluate(
            """
            (() => {
              const style = (sel) => {
                const el = document.querySelector(sel);
                if (!el) return null;
                const cs = getComputedStyle(el);
                return {bg: cs.backgroundColor, color: cs.color, border: cs.borderColor};
              };
              return {
                theme: document.documentElement.dataset.theme,
                stored: localStorage.getItem('egyptNewsTheme'),
                lang: document.documentElement.lang,
                dir: document.documentElement.dir,
                body: style('body'),
                navbar: style('.navbar'),
                panel: style('.wpanel'),
                card: style('.yt-card'),
                buttonLabel: document.querySelector('#btn-toggle-theme .theme-label')?.textContent,
                buttonPressed: document.getElementById('btn-toggle-theme')?.getAttribute('aria-pressed'),
                overflow: document.documentElement.scrollWidth - window.innerWidth,
                cssLoaded: [...document.styleSheets].some(s => String(s.href).includes('styles.css')),
                rtlOrder: getComputedStyle(document.querySelector('.navbar')).direction,
              };
            })()
            """
        )
        record("initial_theme", base_state)

        # Verify the OS dark-preference fallback with no stored choice.
        cdp.command(
            "Emulation.setEmulatedMedia",
            {"features": [{"name": "prefers-color-scheme", "value": "dark"}]},
        )
        cdp.evaluate("localStorage.removeItem('egyptNewsTheme'); location.reload();")
        time.sleep(4)
        os_dark = cdp.evaluate(
            """(() => ({
                theme: document.documentElement.dataset.theme,
                stored: localStorage.getItem('egyptNewsTheme'),
                prefersDark: window.matchMedia('(prefers-color-scheme: dark)').matches,
                card: getComputedStyle(document.querySelector('.yt-card')).backgroundColor,
            }))()"""
        )
        record("os_dark_fallback", os_dark)
        cdp.command("Emulation.setEmulatedMedia", {"features": []})

        def shot(name):
            data = cdp.command("Page.captureScreenshot", {"format": "png", "fromSurface": True})
            (OUT / name).write_bytes(base64.b64decode(data["data"]))

        # Ensure dark mode first, then capture.
        cdp.evaluate("localStorage.setItem('egyptNewsTheme','dark'); location.reload();")
        time.sleep(4)
        dark_state = cdp.evaluate(
            """(() => {
              const cs = (sel) => { const el = document.querySelector(sel); return el ? getComputedStyle(el).backgroundColor : null; };
              return {theme: document.documentElement.dataset.theme,
                      body: cs('body'), panel: cs('.wpanel'), card: cs('.yt-card'),
                      mapWrap: cs('#globe-canvas-wrap'),
                      stored: localStorage.getItem('egyptNewsTheme')};
            })()"""
        )
        record("dark_applied", dark_state)
        cdp.evaluate("document.getElementById('btn-toggle-theme').click()")
        time.sleep(1.2)
        light_state = cdp.evaluate(
            """(() => {
              const cs = (sel) => { const el = document.querySelector(sel); return el ? getComputedStyle(el).backgroundColor : null; };
              return {theme: document.documentElement.dataset.theme,
                      body: cs('body'), panel: cs('.wpanel'), card: cs('.yt-card'),
                      mapWrap: cs('#globe-canvas-wrap'),
                      stored: localStorage.getItem('egyptNewsTheme'),
                      label: document.querySelector('#btn-toggle-theme .theme-label')?.textContent};
            })()"""
        )
        record("light_applied", light_state)
        shot("ui_theme_light_home.png")

        # Reload to verify persistence and that no-flash attribute is present before CSS.
        cdp.evaluate("location.reload()")
        time.sleep(4)
        persisted = cdp.evaluate(
            """(() => {
              const html = document.documentElement;
              const scripts = [...document.head.querySelectorAll('script')].map(s => s.textContent.slice(0, 40));
              const links = [...document.head.querySelectorAll('link[rel=stylesheet]')].map(l => l.getAttribute('href'));
              return {theme: html.dataset.theme, stored: localStorage.getItem('egyptNewsTheme'),
                      scripts, links,
                      inlineBeforeStylesheet: (() => {
                        const nodes = [...document.head.children];
                        const i = nodes.findIndex(n => n.tagName === 'SCRIPT' && (n.textContent || '').includes('egyptNewsTheme'));
                        const j = nodes.findIndex(n => n.tagName === 'LINK' && (n.getAttribute('href') || '').includes('styles.css'));
                        return i >= 0 && j >= 0 && i < j;
                      })()};
            })()"""
        )
        record("theme_persistence", persisted)

        # Toggle back to dark for the YouTube captures.
        cdp.evaluate("document.getElementById('btn-toggle-theme').click()")
        time.sleep(1.0)
        shot("ui_theme_dark_home.png")

        # Open YouTube tab.
        cdp.evaluate("document.querySelector('[data-target=\"tab-youtube\"]').click()")
        time.sleep(15.0)
        cdp.evaluate("window.scrollTo(0, document.getElementById('tab-youtube').getBoundingClientRect().top + window.scrollY - 80)")
        time.sleep(1.0)
        yt_state = cdp.evaluate(
            """(() => {
              const tab = document.getElementById('tab-youtube');
              const funnel = document.getElementById('yt-funnel');
              const views = [...document.querySelectorAll('.yt-view-btn')].map(b => ({label: b.textContent.trim(), selected: b.getAttribute('aria-selected'), view: b.dataset.ytView}));
              return {
                tabActive: tab.classList.contains('active'),
                meta: (document.getElementById('yt-registry-meta')?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 400),
                activeView: [...document.querySelectorAll('.yt-view')].filter(v => !v.classList.contains('hidden')).map(v => v.id),
                funnelText: (funnel?.innerText || '').replace(/\\s+/g, ' ').trim(),
                funnelCards: funnel ? funnel.querySelectorAll('.yt-funnel-step').length : 0,
                summaryText: (document.getElementById('yt-transcript-stats')?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 700),
                notices: (document.getElementById('yt-notices')?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 500),
                channels: (document.getElementById('yt-top-channels')?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 500),
                views,
                overflow: document.documentElement.scrollWidth - window.innerWidth,
              };
            })()"""
        )
        record("youtube_overview", yt_state)
        shot("ui_youtube_overview_dark.png")

        # Switch through all four views.
        view_results = {}
        for view in ["videos", "operations", "details", "overview"]:
            cdp.evaluate(f"document.querySelector('.yt-view-btn[data-yt-view=\"{view}\"]').click()")
            time.sleep(1.4)
            view_results[view] = cdp.evaluate(
                """(() => ({
                    visible: [...document.querySelectorAll('.yt-view')].filter(v => !v.classList.contains('hidden')).map(v => v.id),
                    selected: [...document.querySelectorAll('.yt-view-btn')].filter(b => b.getAttribute('aria-selected') === 'true').map(b => b.dataset.ytView),
                    counts: {
                      videos: document.querySelectorAll('#yt-video-list .yt-row').length,
                      runs: document.querySelectorAll('#yt-runs-list .yt-row').length,
                      approvals: document.querySelectorAll('#yt-approvals-list .yt-row').length,
                      candidates: document.querySelectorAll('#yt-candidates-list .yt-row').length,
                      verified: document.querySelectorAll('#yt-verified-list .yt-row').length,
                    },
                    empty: document.querySelectorAll('.yt-empty').length,
                }))()"""
            )
            shot(f"ui_youtube_view_{view}_dark.png")
        record("youtube_views", view_results)

        # Verify the interrupted-run label is rendered in Arabic.
        cdp.evaluate("document.querySelector('.yt-view-btn[data-yt-view=\"operations\"]').click()")
        time.sleep(1.2)
        record(
            "youtube_runs_text",
            cdp.evaluate(
                "(document.getElementById('yt-runs-list')?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 1400)"
            ),
        )

        # Light mode YouTube capture.
        cdp.evaluate("document.getElementById('btn-toggle-theme').click()")
        time.sleep(1.5)
        cdp.evaluate("document.querySelector('.yt-view-btn[data-yt-view=\"overview\"]').click()")
        time.sleep(1.2)
        light_yt = cdp.evaluate(
            """(() => {
              const cs = (sel) => { const el = document.querySelector(sel); return el ? getComputedStyle(el).backgroundColor : null; };
              return {theme: document.documentElement.dataset.theme,
                      funnelCard: cs('#yt-funnel .yt-funnel-step'),
                      card: cs('.yt-card'),
                      notice: cs('.yt-notice'),
                      textColor: (() => { const el = document.querySelector('.yt-funnel-step'); return el ? getComputedStyle(el).color : null; })()};
            })()"""
        )
        record("youtube_light", light_yt)
        shot("ui_youtube_overview_light.png")

        # Chat panel: open and inspect Arabic labels + date controls.
        cdp.evaluate("document.getElementById('rag-fab').click()")
        time.sleep(1.2)
        chat = cdp.evaluate(
            """(() => {
              const preset = document.getElementById('rag-date-preset');
              const options = [...preset.options].map(o => o.textContent.trim());
              preset.value = 'custom';
              preset.dispatchEvent(new Event('change', {bubbles: true}));
              const fromHidden = document.getElementById('rag-date-from').classList.contains('hidden');
              const toHidden = document.getElementById('rag-date-to').classList.contains('hidden');
              return {
                open: !document.getElementById('rag-chat-panel').classList.contains('hidden'),
                labels: {
                  close: document.querySelector('.rag-close-btn')?.getAttribute('aria-label') || document.querySelector('.rag-close-btn')?.title,
                  source: document.getElementById('rag-source-filter')?.getAttribute('aria-label'),
                  date: preset.getAttribute('aria-label'),
                  input: document.getElementById('rag-input')?.getAttribute('aria-label'),
                },
                options,
                customFromVisible: !fromHidden,
                customToVisible: !toHidden,
                quickPrompts: [...document.querySelectorAll('.rag-chip')].map(b => b.textContent.trim()),
                banner: (document.querySelector('#rag-messages .rag-bubble')?.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 350),
              };
            })()"""
        )
        record("chat_panel", chat)
        shot("ui_chat_light.png")

        errors = cdp.evaluate("window.__uiErrors || []")
        results["errors"] = errors
        record("js_errors", errors)

        (OUT / "ui_theme_yt_verify.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        cdp.ws.close()
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(PROFILE)], check=False)


if __name__ == "__main__":
    main()
