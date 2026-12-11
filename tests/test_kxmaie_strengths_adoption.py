"""Offline unit tests for adopted strengths:
1. Source-diversity reranking (_diversify_candidates)
2. Zero-quota channel /shorts & /videos feed polling
3. Transcript-only Gold LLM enrichment for YouTube videos
4. Fail-closed local faster-whisper ASR with preserved timestamps
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.local_whisper_transcription import (
    LocalWhisperConfig,
    LocalWhisperDisabledError,
    transcribe_audio_chunks_with_whisper,
)
from src.public_transcript_pipeline import acquire_public_transcript
from src.rag_engine import _diversify_candidates
from src.youtube_channel_feeds import build_channel_feed_url, poll_channel_feeds
from src.youtube_gold_enrichment import (
    build_gold_input_from_transcript,
    persist_youtube_gold_analysis,
)


class SourceDiversityRerankingTests(unittest.TestCase):
    def _item(self, aid: int, source: str, title: str, score: float, stype: str = "newspaper"):
        return {
            "article_id": aid,
            "source_id": str(aid),
            "source_type": stype,
            "source_name": source,
            "title": title,
            "score": score,
        }

    def test_broad_query_promotes_distinct_outlets_before_repeating(self):
        ranked = [
            self._item(1, "القاهرة 24", "خبر أول من القاهرة 24 حول الاقتصاد المصري اليوم", 0.95),
            self._item(2, "القاهرة 24", "خبر ثان من القاهرة 24 حول البورصة المصرية اليوم", 0.92),
            self._item(3, "القاهرة 24", "خبر ثالث من القاهرة 24 حول البنك المركزي اليوم", 0.90),
            self._item(4, "اليوم السابع", "تطورات أسعار الذهب والعملات في السوق المحلي اليوم", 0.85),
            self._item(5, "مصراوي", "بيان وزارة المالية بشأن الموازنة العامة الجديدة", 0.82),
        ]
        result = _diversify_candidates(ranked, top_k=3, broad_query=True)
        sources = [r["source_name"] for r in result]
        self.assertEqual(sources, ["القاهرة 24", "اليوم السابع", "مصراوي"])

    def test_near_identical_long_headline_is_deduplicated(self):
        dup_title = "ارتفاع أسعار الذهب اليوم في الصاغة المصرية وعيار 21 يسجل رقماً جديداً"
        ranked = [
            self._item(1, "القاهرة 24", dup_title, 0.95),
            self._item(2, "اليوم السابع", dup_title + "!!", 0.94),
            self._item(3, "مصراوي", "تقرير مفصل عن حركة البيع والشراء في سوق الصاغة اليوم", 0.80),
        ]
        result = _diversify_candidates(ranked, top_k=2, broad_query=False)
        self.assertEqual([r["article_id"] for r in result], [1, 3])

    def test_explicit_detected_source_is_uncapped(self):
        ranked = [
            self._item(1, "اليوم السابع", "تقرير أول مفصل من اليوم السابع حول الصحة", 0.95),
            self._item(2, "اليوم السابع", "تقرير ثان مفصل من اليوم السابع حول التعليم", 0.91),
            self._item(3, "اليوم السابع", "تقرير ثالث مفصل من اليوم السابع حول النقل", 0.88),
            self._item(4, "مصراوي", "تقرير رابع من مصراوي حول السياحة", 0.80),
        ]
        result = _diversify_candidates(
            ranked, top_k=3, detected_source="اليوم السابع", broad_query=True
        )
        self.assertEqual([r["article_id"] for r in result], [1, 2, 3])

    def test_single_outlet_backfills_when_no_other_outlet_exists(self):
        ranked = [
            self._item(1, "القاهرة 24", "تقرير أول فريد حول مشروع القطار السريع في الصعيد", 0.95),
            self._item(2, "القاهرة 24", "تقرير ثان فريد حول محطة أسوان الجديدة للقطار", 0.90),
            self._item(3, "القاهرة 24", "تقرير ثالث فريد حول جدول تشغيل القطارات الحديثة", 0.85),
        ]
        result = _diversify_candidates(ranked, top_k=3, broad_query=True)
        self.assertEqual([r["article_id"] for r in result], [1, 2, 3])


class ZeroQuotaChannelFeedsTests(unittest.TestCase):
    def test_build_channel_feed_url_validates_tab_and_handle(self):
        self.assertEqual(
            build_channel_feed_url("@eXtranewsTV", "shorts"),
            "https://www.youtube.com/@eXtranewsTV/shorts",
        )
        self.assertEqual(
            build_channel_feed_url("youm7", "videos"),
            "https://www.youtube.com/@youm7/videos",
        )
        with self.assertRaises(ValueError):
            build_channel_feed_url("@youm7", "invalid_tab")

    def test_poll_channel_feeds_classifies_shorts_and_videos_with_zero_api_quota(self):
        def fake_extractor(feed_url: str, *, limit: int, timeout_seconds: float):
            if feed_url.endswith("/shorts"):
                return [
                    {
                        "id": "AbCdEfGh123",
                        "title": "عاجل.. أسعار الذهب اليوم في مصر",
                        "duration": 45,
                        "upload_date": "20261209",
                        "channel": "إكسترا نيوز",
                    },
                    {"id": "bad_id", "title": "ignored invalid id"},
                ]
            return [
                {
                    "id": "ZyXwVuTs987",
                    "title": "نشرة الأخبار المسائية من القاهرة",
                    "duration": 620,
                    "timestamp": 1796800000,
                    "channel": "إكسترا نيوز",
                }
            ]

        res = poll_channel_feeds(
            channels=[{"name": "إكسترا نيوز", "handle": "@eXtranewsTV"}],
            limit_per_tab=3,
            extractor=fake_extractor,
        )
        self.assertEqual(res["tabs_polled"], 2)
        self.assertEqual(len(res["videos"]), 2)
        short_v, long_v = res["videos"]
        self.assertEqual(short_v["video_type"], "short")
        self.assertEqual(short_v["video_url"], "https://www.youtube.com/shorts/AbCdEfGh123")
        self.assertEqual(short_v["discovery_source"], "channel_feed_ytdlp")
        self.assertEqual(long_v["video_type"], "video")
        self.assertEqual(long_v["video_url"], "https://www.youtube.com/watch?v=ZyXwVuTs987")


class TranscriptOnlyGoldEnrichmentTests(unittest.TestCase):
    def test_rejects_short_or_missing_transcript_never_uses_title(self):
        self.assertIsNone(
            build_gold_input_from_transcript(
                {
                    "source_id": "AbCdEfGh123",
                    "title": "عنوان طويل جدًا لا يجب استخدامه أبدًا كدليل أو نص للتحليل",
                    "transcript_text": "قصير",
                }
            )
        )
        long_transcript = "أعلنت وزارة الصحة المصرية عن تطوير خمسة مستشفيات مركزية في محافظة أسيوط خلال العام الجاري بتكلفة إجمالية واضحة."
        payload = build_gold_input_from_transcript(
            {
                "source_id": "AbCdEfGh123",
                "canonical_url": "https://www.youtube.com/watch?v=AbCdEfGh123",
                "source_name": "إكسترا نيوز",
                "title": "تطوير المستشفيات في أسيوط",
                "transcript_text": long_transcript,
            }
        )
        self.assertIsNotNone(payload)
        self.assertEqual(payload["content"], long_transcript)

    def test_persist_gold_links_source_document_and_never_touches_chunks(self):
        executed_sql: list[str] = []

        class FakeCursor:
            def execute(self, sql, params=None):
                executed_sql.append(str(sql))

        with (
            patch("src.youtube_gold_enrichment._upsert_article", return_value=777) as mock_art,
            patch("src.youtube_gold_enrichment._replace_entities", return_value=2),
            patch("src.youtube_gold_enrichment._replace_country_impacts", return_value=1),
            patch("src.youtube_gold_enrichment._upsert_event", return_value=(1, 1)),
            patch("src.youtube_gold_enrichment._replace_issues", return_value=1),
        ):
            counts = persist_youtube_gold_analysis(
                FakeCursor(),
                source_document_id=42,
                analyzed={
                    "canonical_url": "https://www.youtube.com/watch?v=AbCdEfGh123",
                    "source_name": "إكسترا نيوز",
                    "title": "تقرير ميداني",
                    "summary_generated": "ملخص من النص المفرغ.",
                    "entities": [{"name": "وزارة الصحة", "type": "مؤسسة"}],
                },
            )
        self.assertEqual(counts["article_id"], 777)
        self.assertEqual(mock_art.call_args.kwargs["source_document_id"], 42)
        self.assertFalse(any("article_chunks" in s for s in executed_sql))


class FailClosedLocalWhisperTests(unittest.TestCase):
    def test_default_config_is_fail_closed(self):
        cfg = LocalWhisperConfig.from_env({})
        self.assertFalse(cfg.enabled)
        with self.assertRaises(LocalWhisperDisabledError):
            transcribe_audio_chunks_with_whisper([{"path": "fake.wav", "start_ms": 0}], config=cfg)

    def test_preserves_chunk_offset_millisecond_timestamps(self):
        class FakeWhisperModel:
            def transcribe(self, path, language=None, beam_size=1, vad_filter=True):
                segs = [
                    SimpleNamespace(start=1.25, end=4.5, text="أهلا بكم في نشرة أخبار مصر"),
                    SimpleNamespace(start=5.0, end=8.75, text="سجل عيار 21 نحو 5910 جنيهات"),
                ]
                return segs, SimpleNamespace(language="ar")

        cfg = LocalWhisperConfig(enabled=True, model_size="small")
        res = transcribe_audio_chunks_with_whisper(
            [{"path": "chunk2.wav", "start_ms": 60_000}],
            config=cfg,
            model_loader=lambda _c: FakeWhisperModel(),
        )
        self.assertTrue(res["timestamps_available"])
        self.assertEqual(res["provider"], "local_whisper")
        self.assertEqual(res["provenance"], "asr_from_public_audio")
        self.assertEqual(res["segments"][0]["start_ms"], 61_250)
        self.assertEqual(res["segments"][0]["end_ms"], 64_500)
        self.assertEqual(res["segments"][1]["start_ms"], 65_000)
        self.assertEqual(res["segments"][1]["end_ms"], 68_750)

    def test_pipeline_never_uses_local_whisper_as_fallback(self):
        video = {
            "video_id": "AbCdEfGh123",
            "title": "نشرة الأخبار",
            "channel_title": "إكسترا نيوز",
            "original_url": "https://www.youtube.com/watch?v=AbCdEfGh123",
        }
        result = acquire_public_transcript(
            video,
            providers=(),
            allow_cohere=False,
            allow_local_whisper=True,
            local_whisper_config=LocalWhisperConfig(enabled=True, model_size="small"),
            local_whisper_model_loader=lambda _c: self.fail("Whisper must not be loaded"),
            audio_permitted=True,
            keep_audio=False,
        )
        self.assertIsNone(result.transcript)
        self.assertFalse(any(a.provider == "local_whisper" and a.outcome == "succeeded" for a in result.attempts))
        self.assertTrue(any(a.reason == "whisper_fallback_not_permitted" for a in result.attempts))


if __name__ == "__main__":
    unittest.main()
