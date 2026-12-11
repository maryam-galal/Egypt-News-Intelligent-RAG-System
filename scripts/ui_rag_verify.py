"""Headless Chrome UI check for the live RAG chat and YouTube citations."""
from __future__ import annotations

import base64
import json
import os
import socket
import struct
import subprocess
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

CHROME = Path(os.environ["LOCALAPPDATA"]) / "Google" / "Chrome" / "Application" / "chrome.exe"
OUT = Path(__file__).resolve().parent.parent / "logs" / "ui"
OUT.mkdir(parents=True, exist_ok=True)
PROFILE = Path(os.environ["TEMP"]) / "chrome-rag-ui-check"
DEBUG_PORT = 9224
BASE = "http://127.0.0.1:8000/"


def wait_http(url: str, timeout: float = 25.0) -> dict:
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                return json.load(response)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(0.25)
    raise RuntimeError(f"Chrome debug endpoint unavailable: {last_error}")


class WebSocket:
    def __init__(self, url: str) -> None:
        parts = urlsplit(url)
        self.sock = socket.create_connection((parts.hostname, parts.port), timeout=60)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        target = parts.path + (f"?{parts.query}" if parts.query else "")
        request = (
            f"GET {target} HTTP/1.1\r\n"
            f"Host: {parts.hostname}:{parts.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode("ascii"))
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed")
            response += chunk
        if b" 101 " not in response.split(b"\r\n", 1)[0]:
            raise RuntimeError(response.decode("utf-8", "replace"))

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header += struct.pack(">H", length)
        else:
            header.append(0x80 | 127)
            header += struct.pack(">Q", length)
        mask = os.urandom(4)
        header += mask
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _read_exact(self, count: int) -> bytes:
        data = b""
        while len(data) < count:
            chunk = self.sock.recv(count - len(data))
            if not chunk:
                raise RuntimeError("WebSocket closed")
            data += chunk
        return data

    def recv_text(self) -> str:
        while True:
            first, second = self._read_exact(2)
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            length = second & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else None
            payload = self._read_exact(length)
            if mask:
                payload = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
            if opcode == 0x8:
                raise RuntimeError("WebSocket close frame")
            if opcode == 0x9:
                self.sock.sendall(bytes([0x8A, 0x80 | len(payload)]) + os.urandom(4) + payload)
                continue
            if opcode in (0x1, 0x2):
                return payload.decode("utf-8")

    def close(self) -> None:
        self.sock.close()


class CDP:
    def __init__(self, ws_url: str) -> None:
        self.ws = WebSocket(ws_url)
        self.next_id = 0

    def command(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        command_id = self.next_id
        message = {"id": command_id, "method": method}
        if params:
            message["params"] = params
        self.ws.send_text(json.dumps(message))
        while True:
            reply = json.loads(self.ws.recv_text())
            if reply.get("id") == command_id:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply.get("result", {})

    def evaluate(self, expression: str):
        result = self.command(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": True,
                "userGesture": True,
            },
        )
        return result.get("result", {}).get("value")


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
            "--window-size=1440,1200",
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
        cdp.command("Page.navigate", {"url": BASE})

        deadline = time.time() + 30
        while time.time() < deadline:
            ready = cdp.evaluate("document.readyState")
            has_fab = cdp.evaluate("!!document.getElementById('rag-fab')")
            if ready == "complete" and has_fab:
                break
            time.sleep(0.25)

        print("PAGE", json.dumps(cdp.evaluate("({href: location.href, title: document.title})"), ensure_ascii=False))
        cdp.evaluate("document.getElementById('rag-fab').click()")
        time.sleep(1.2)
        panel = cdp.evaluate(
            "(() => { const p = document.getElementById('rag-chat-panel'); return {exists: !!p, open: !!p && !p.classList.contains('hidden')}; })()"
        )
        print("PANEL", json.dumps(panel, ensure_ascii=False))

        question = "ما حالة الطقس في القاهرة يوم 3 ديسمبر 2026؟"
        cdp.evaluate(
            """
            (() => {
              const input = document.getElementById('rag-input');
              const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
              setter.call(input, %s);
              input.dispatchEvent(new Event('input', {bubbles: true}));
              input.dispatchEvent(new Event('change', {bubbles: true}));
            })()
            """
            % json.dumps(question, ensure_ascii=False)
        )
        time.sleep(0.3)
        cdp.evaluate("document.getElementById('rag-form').requestSubmit()")

        deadline = time.time() + 120
        state = None
        while time.time() < deadline:
            state = cdp.evaluate(
                """
                (() => {
                  const bots = [...document.querySelectorAll('#rag-messages .rag-msg-bot')];
                  const last = bots[bots.length - 1];
                  const sources = [...document.querySelectorAll('#rag-messages .rag-source-item')];
                  return {
                    botCount: bots.length,
                    answer: last ? last.querySelector('.rag-bubble')?.textContent.trim().slice(0, 900) : '',
                    sourceCount: sources.length,
                    youtubeCount: document.querySelectorAll('#rag-messages .rag-youtube-citation').length,
                    timestamps: [...document.querySelectorAll('#rag-messages .rag-source-metadata')].map((n) => n.textContent.replace(/\\s+/g, ' ').trim()).filter((t) => t.includes('Video timestamp')),
                    hrefs: sources.map((a) => a.getAttribute('href')),
                  };
                })()
                """
            )
            if state and state["sourceCount"] > 0 and "درجه" in (state["answer"] or ""):
                break
            time.sleep(0.5)
        print("CHAT", json.dumps(state, ensure_ascii=False))

        shot = cdp.command("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        (OUT / "ui_rag_weather.png").write_bytes(base64.b64decode(shot["data"]))
        (OUT / "ui_rag_weather.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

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
