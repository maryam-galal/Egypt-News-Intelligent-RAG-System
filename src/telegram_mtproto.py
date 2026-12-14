"""Telegram MTProto Auto-Discovery & Real-Time Streaming Collector (Telethon).

Capabilities:
1. `--discover`: Uses Telegram's official `contacts.Search` API to automatically discover
   active public Egyptian news channels across all of Telegram and merge them into
   `config/telegram_sources.json`.
2. `--backfill`: Pulls the latest messages from all configured/discovered Telegram channels
   and ingests them through Qwen Gold LLM + Ollama Embeddings into PostgreSQL.
3. `--stream`: Real-time event listener (`events.NewMessage`) that ingests breaking news
   within seconds of publication into PostgreSQL + Hybrid RAG.

Setup (Free via https://my.telegram.org -> API development tools):
Add to `.env`:
    TELEGRAM_API_ID=12345678
    TELEGRAM_API_HASH=your_api_hash_here
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psycopg2

from src.db_loader import _load_env_file, get_db_config
from src.telegram_collector import (
    TELEGRAM_CONFIG_PATH,
    _clean_telegram_text,
    load_telegram_sources_config,
    process_and_ingest_telegram_post,
)

logger = logging.getLogger("telegram_mtproto")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

SESSION_PATH = PROJECT_ROOT / "data" / "telegram_news_session"

DISCOVERY_KEYWORDS = [
    # أخبار مصر العاجلة والمحافظات
    "أخبار مصر",
    "عاجل مصر",
    "حوادث مصر",
    "أخبار المحافظات",
    "أخبار القاهرة",
    "أخبار الإسكندرية",
    # الاقتصاد والأسعار والبورصة
    "اقتصاد مصر",
    "أسعار الذهب مصر",
    "سعر الدولار مصر",
    "البورصة المصرية",
    # الرياضة المصرية
    "الدوري المصري",
    "أخبار الأهلي",
    "أخبار الزمالك",
    # الخدمات والتعليم والصحة والطقس
    "التربية والتعليم مصر",
    "وزارة الصحة مصر",
    "الطقس في مصر",
    "الأرصاد الجوية مصر",
    # الصحف والقنوات الإخبارية المصرية
    "اليوم السابع",
    "المصري اليوم",
    "القاهرة 24",
    "صدى البلد",
    "إكسترا نيوز",
    "مصراوي",
    "جريدة الشروق",
    "بوابة الأهرام",
    "جريدة الوطن",
]

_NON_NEWS_CHANNEL_RE = re.compile(
    r"(?:بيع|شراء|عقار|وظائف|توظيف|تخفيضات|عروض|أفلام|مسلسلات|مباريات بث|مراهنات|تداول|فوركس|كريبتو|توصيات|"
    r"للربح|ربح|tiktok\s*shop|سات|شرکت|بازنشستگان|کارکنان|نودز|سكس|إباحي|اباحي|قحاب|نيك|محنة|مراهقات|اثارة|إثارة|"
    r"دروس|مذكرات|ملازم|ملخصات|شحن شدات|ببجي|حسابات|متجر|كود خصم|¥)",
    flags=re.IGNORECASE,
)


def _get_telegram_credentials() -> tuple[int, str]:
    """Load TELEGRAM_API_ID and TELEGRAM_API_HASH from environment / .env."""
    _load_env_file()
    raw_id = os.environ.get("TELEGRAM_API_ID", "").strip()
    api_hash = os.environ.get("TELEGRAM_API_HASH", "").strip()
    if not raw_id or not api_hash:
        raise RuntimeError(
            "Missing TELEGRAM_API_ID or TELEGRAM_API_HASH in .env.\n"
            "Get them free in 1 minute from https://my.telegram.org -> API development tools."
        )
    return int(raw_id), api_hash


def _create_client():
    from telethon import TelegramClient

    api_id, api_hash = _get_telegram_credentials()
    SESSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    return TelegramClient(str(SESSION_PATH), api_id, api_hash)


async def discover_egypt_news_channels(
    keywords: list[str] | None = None,
    limit_per_keyword: int = 10,
    min_participants: int = 1000,
    save_to_config: bool = True,
) -> list[dict[str, Any]]:
    """Search Telegram globally via contacts.Search to auto-discover Egyptian news channels."""
    from telethon.tl.functions.contacts import SearchRequest
    from telethon.tl.types import Channel

    search_terms = keywords or DISCOVERY_KEYWORDS
    cfg = load_telegram_sources_config()
    existing_handles = {
        (ch.get("handle") or "").lower()
        for ch in (cfg.get("telegram_channels") or [])
        if ch.get("handle")
    }

    newly_found: list[dict[str, Any]] = []
    seen_handles = set(existing_handles)

    client = _create_client()
    async with client:
        for kw in search_terms:
            try:
                res = await client(SearchRequest(q=kw, limit=limit_per_keyword))
                for chat in res.chats:
                    if not isinstance(chat, Channel) or not getattr(chat, "broadcast", False):
                        continue
                    username = (chat.username or "").strip()
                    if not username or username.lower() in seen_handles:
                        continue
                    title = (chat.title or username).strip()
                    if _NON_NEWS_CHANNEL_RE.search(title):
                        continue
                    members = getattr(chat, "participants_count", None) or 0
                    if members and members < min_participants:
                        continue

                    seen_handles.add(username.lower())
                    entry = {
                        "source_name": f"{title} (تليجرام)",
                        "handle": username,
                        "participants": members,
                        "discovered_by": kw,
                    }
                    newly_found.append(entry)
                    logger.info(f"Discovered Telegram Channel: @{username} | {title} (members: {members:,})")
            except Exception as exc:
                logger.warning(f"Telegram SearchRequest failed for '{kw}': {exc}")

    if save_to_config and newly_found:
        tg_list = cfg.setdefault("telegram_channels", [])
        for ch in newly_found:
            tg_list.append(
                {
                    "source_name": ch["source_name"],
                    "handle": ch["handle"],
                    "egypt_focus": True,
                }
            )
        with open(TELEGRAM_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(newly_found)} newly discovered channels to {TELEGRAM_CONFIG_PATH}.")

    return newly_found


async def backfill_telegram_channels(
    limit_per_channel: int = 5,
    use_llm_analysis: bool = True,
) -> dict[str, int]:
    """Pull latest messages from all configured Telegram channels via MTProto API."""
    cfg = load_telegram_sources_config()
    channels = cfg.get("telegram_channels") or []
    fetched = 0
    ingested = 0

    client = _create_client()
    async with client:
        with psycopg2.connect(**get_db_config()) as conn:
            for ch in channels:
                handle = (ch.get("handle") or "").strip()
                source_name = ch.get("source_name") or f"@{handle} (تليجرام)"
                if not handle:
                    continue
                try:
                    async for msg in client.iter_messages(handle, limit=limit_per_channel):
                        raw_text = (msg.message or "").strip()
                        clean_text = _clean_telegram_text(raw_text)
                        if len(clean_text) < 30:
                            continue
                        fetched += 1
                        first_line = clean_text.splitlines()[0].strip()
                        post = {
                            "canonical_url": f"https://t.me/{handle}/{msg.id}",
                            "title": first_line[:130] if len(first_line) > 15 else clean_text[:130],
                            "content_text": clean_text,
                            "published_at": msg.date or datetime.now(timezone.utc),
                            "platform": "telegram",
                        }
                        try:
                            if process_and_ingest_telegram_post(
                                conn, post, source_name=source_name, use_llm_analysis=use_llm_analysis
                            ):
                                ingested += 1
                        except Exception as exc:
                            conn.rollback()
                            logger.error(f"DB/LLM ingest failed for @{handle}/{msg.id}: {exc}")
                except Exception as exc:
                    logger.warning(f"Failed reading @{handle} via MTProto: {exc}")

    if ingested:
        try:
            from src.rag_engine import sync_rag_chunks_and_embeddings

            sync_stats = sync_rag_chunks_and_embeddings()
            logger.info(
                "MTProto RAG sync: chunks_inserted=%s chunks_embedded=%s",
                sync_stats.get("chunks_inserted", 0),
                sync_stats.get("chunks_embedded", 0),
            )
        except Exception as exc:
            logger.warning(f"RAG sync after MTProto backfill failed: {exc}")

    try:
        from src.rag_engine import _GLOBAL_RAG_CACHE

        _GLOBAL_RAG_CACHE.clear()
    except Exception:
        pass

    logger.info(f"MTProto Backfill finished: fetched={fetched}, ingested={ingested}")
    return {"fetched": fetched, "ingested": ingested}


async def stream_realtime_telegram_news(use_llm_analysis: bool = True) -> None:
    """Real-time event listener ingesting new posts within seconds across all configured channels."""
    from telethon import events

    cfg = load_telegram_sources_config()
    channels = cfg.get("telegram_channels") or []
    handle_to_name = {
        (ch.get("handle") or "").lower(): ch.get("source_name") or f"@{ch.get('handle')} (تليجرام)"
        for ch in channels
        if ch.get("handle")
    }
    handles = list(handle_to_name.keys())
    if not handles:
        raise RuntimeError("No Telegram channels configured in config/telegram_sources.json.")

    client = _create_client()
    await client.start()
    logger.info(f"Listening in REAL-TIME to {len(handles)} Telegram channels: {handles}")

    @client.on(events.NewMessage(chats=handles))
    async def _on_new_message(event):
        raw_text = (event.raw_text or "").strip()
        clean_text = _clean_telegram_text(raw_text)
        if len(clean_text) < 30:
            return
        chat = await event.get_chat()
        username = (getattr(chat, "username", None) or "").strip()
        source_name = handle_to_name.get(username.lower(), f"{getattr(chat, 'title', username)} (تليجرام)")
        first_line = clean_text.splitlines()[0].strip()
        post = {
            "canonical_url": f"https://t.me/{username}/{event.id}" if username else f"https://t.me/c/{event.chat_id}/{event.id}",
            "title": first_line[:130] if len(first_line) > 15 else clean_text[:130],
            "content_text": clean_text,
            "published_at": event.date or datetime.now(timezone.utc),
            "platform": "telegram",
        }
        try:
            with psycopg2.connect(**get_db_config()) as conn:
                if process_and_ingest_telegram_post(
                    conn, post, source_name=source_name, use_llm_analysis=use_llm_analysis
                ):
                    # Realtime mode indexes each new post immediately so the
                    # next question can retrieve it; the sync only processes
                    # pending chunks, so the cost stays bounded.
                    try:
                        from src.rag_engine import sync_rag_chunks_and_embeddings

                        sync_rag_chunks_and_embeddings()
                    except Exception as sync_exc:
                        logger.warning(f"[REALTIME] RAG sync failed: {sync_exc}")
                    from src.rag_engine import _GLOBAL_RAG_CACHE

                    _GLOBAL_RAG_CACHE.clear()
                    logger.info(f"[REALTIME] Ingested live breaking news from {source_name}: {post['title'][:55]}")
        except Exception as exc:
            logger.error(f"[REALTIME] Failed ingesting live post: {exc}")

    await client.run_until_disconnected()


def main() -> None:
    parser = argparse.ArgumentParser(description="Telegram MTProto Auto-Discovery & Real-Time Stream (Telethon)")
    parser.add_argument("--discover", action="store_true", help="اكتشاف قنوات أخبار مصرية جديدة على تليجرام وإضافتها")
    parser.add_argument("--backfill", action="store_true", help="سحب أحدث الرسائل من القنوات المسجلة عبر MTProto")
    parser.add_argument("--stream", action="store_true", help="تشغيل الاستقبال اللحظي للأخبار العاجلة في نفس الثانية")
    parser.add_argument("--limit", type=int, default=5, help="عدد الرسائل لكل قناة في وضع --backfill")
    parser.add_argument("--no-llm", action="store_true", help="تخطي تحليل Qwen واستخدام التصنيف السريع")
    args = parser.parse_args()

    if args.discover:
        found = asyncio.run(discover_egypt_news_channels())
        print(f"Discovered {len(found)} new Egyptian news Telegram channels.")
    if args.backfill:
        res = asyncio.run(backfill_telegram_channels(limit_per_channel=args.limit, use_llm_analysis=not args.no_llm))
        print("Backfill result:", res)
    if args.stream:
        asyncio.run(stream_realtime_telegram_news(use_llm_analysis=not args.no_llm))
    if not (args.discover or args.backfill or args.stream):
        parser.print_help()


if __name__ == "__main__":
    main()
