"""Offline unit tests for Phase 3: metadata isolation, evidence assessment, discovery & transcript chunking."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone

from src.authorized_transcript_pipeline import build_transcript_chunks
from src.newspaper_on_demand_discovery import _within_date_bounds
from src.public_transcript_pipeline import acquire_public_transcript
from src.rag_engine import _build_president_identity_answer
from src.rag_evidence_assessment import (
    _item_text,
    assess_evidence,
    extract_question_terms,
)
from src.youtube_on_demand_config import OnDemandDiscoveryConfig
from src.youtube_on_demand_discovery import _SEARCH_CACHE, discover_candidates
from src.youtube_public_transcript import AcquiredPublicTranscript


class MetadataIsolationTests(unittest.TestCase):
    def test_president_identity_builder_ignores_youtube_title_metadata(self):
        yt_title_only = {
            "source_type": "youtube",
            "title": "الرئيس عبد الفتاح السيسي يفتتح مشروعًا جديدًا",
            "summary_generated": "الرئيس السيسي في زيارة رسمية",
            "chunks": ["الطقس اليوم معتدل على القاهرة الكبرى والوجه البحري."],
        }
        self.assertIsNone(_build_president_identity_answer("من الرئيس؟", [yt_title_only], 5))

        yt_transcript_evidence = {
            "source_type": "youtube",
            "title": "نشرة الأخبار",
            "summary_generated": "",
            "chunks": ["أكد الرئيس عبد الفتاح السيسي خلال كلمته اليوم أهمية الاستقرار الاقتصادي."],
        }
        ans = _build_president_identity_answer("من الرئيس؟", [yt_transcript_evidence], 5)
        self.assertIsNotNone(ans)
        self.assertIn("عبد الفتاح السيسي", ans)


class HardenedEvidenceAssessmentTests(unittest.TestCase):
    def test_ordinary_acronyms_do_not_trigger_marker_short_circuit(self):
        for q in ("ما موقف IMF من الاقتصاد المصري؟", "تقرير BBC عن أسعار الذهب", "توقعات GDP في مصر"):
            terms = extract_question_terms(q)
            self.assertEqual(terms.markers, (), msg=f"Ordinary acronym must not be a marker in: {q}")
        # Genuine code/synthetic markers with digits still work
        self.assertIn("mixed-demo-2026", extract_question_terms("ملخص MIXED-DEMO-2026").markers)

    def test_timestamp_digits_do_not_falsely_satisfy_count_relation(self):
        yt_no_count = {
            "source_type": "youtube",
            "article_id": 501,
            "title": "تقرير ميداني",
            "chunks": ["[12000-45000 ms][reporter][unknown speaker] شهدت منطقة الوراق حريقًا كبيرًا وتمت السيطرة عليه سريعًا."],
        }
        # Strip header tags check
        self.assertNotIn("12000", _item_text(yt_no_count))
        res = assess_evidence("ما عدد ضحايا حريق الوراق؟", [yt_no_count])
        self.assertFalse(res.sufficient)
        self.assertEqual(res.reason, "insufficient_relation_coverage")

    def test_bi_al_non_location_words_not_tagged_as_locations(self):
        terms = extract_question_terms("هل تم تطبيق الزيادة بالفعل وبالقانون وبالدولار؟")
        self.assertEqual(terms.location_terms, ())

    def test_gaza_location_rejects_gaza_envelope_even_without_preposition(self):
        envelope = {
            "title": "غلاف غزة يشهد استنفارًا",
            "summary_generated": "تحركات في غلاف غزة فقط.",
            "chunks": ["تحركات عسكرية في غلاف غزة."],
        }
        res = assess_evidence("ما أخبار غزة؟", [envelope])
        self.assertFalse(res.sufficient)

    def test_long_video_disjoint_segments_rejected_by_proximity_guard(self):
        long_video = {
            "source_type": "youtube",
            "article_id": 999,
            "title": "نشرة طويلة",
            "chunks": [
                "[10000-20000 ms][anchor][unknown speaker] نتحدث أولًا عن حريق الوراق في الجيزة.",
                "[1500000-1520000 ms][anchor][unknown speaker] وفي خبر منفصل تمامًا ارتفعت أسباب الأزمة الاقتصادية بسبب التضخم.",
            ],
            "_timed_chunks": [
                ("[10000-20000 ms][anchor][unknown speaker] نتحدث أولًا عن حريق الوراق في الجيزة.", 10_000, 20_000),
                ("[1500000-1520000 ms][anchor][unknown speaker] وفي خبر منفصل تمامًا ارتفعت أسباب الأزمة الاقتصادية بسبب التضخم.", 1_500_000, 1_520_000),
            ],
        }
        res = assess_evidence("ما أسباب حريق الوراق في الجيزة؟", [long_video])
        self.assertFalse(res.sufficient)
        self.assertEqual(res.reason, "disjoint_transcript_segments")

    def test_low_quality_youtube_transcript_rejected_at_assessment_time(self):
        bad_yt = {
            "source_type": "youtube",
            "article_id": 777,
            "title": "حريق الوراق",
            "chunks": ["حريق " * 30],
        }
        res = assess_evidence("ما تفاصيل حريق الوراق؟", [bad_yt])
        self.assertFalse(res.sufficient)
        self.assertEqual(res.reason, "low_quality_transcript")

    def test_explicit_past_year_enforces_temporal_match(self):
        wrong_year = {
            "source_type": "newspaper",
            "published_at": "2026-12-01",
            "title": "تقرير الميزانية العامة",
            "summary_generated": "أعلنت الوزارة تفاصيل الميزانية العامة الجديدة.",
            "chunks": ["أعلنت الوزارة تفاصيل الميزانية العامة الجديدة لعام 2026."],
        }
        res = assess_evidence("ما تفاصيل الميزانية العامة 2024؟", [wrong_year])
        self.assertFalse(res.sufficient)
        self.assertEqual(res.reason, "temporal_mismatch")


class DiscoveryAndTranscriptChunkingTests(unittest.TestCase):
    def test_youtube_search_cache_hits_across_different_microsecond_calls(self):
        _SEARCH_CACHE.clear()
        calls = []

        class FakeClient:
            timeout = 15.0
            retries = 1
            request_count = 0

            def request(self, endpoint, params):
                self.request_count += 1
                calls.append((endpoint, params))
                return {"items": []}

        cfg = OnDemandDiscoveryConfig(enabled=True, max_queries=1, metadata_cache_fallback=False)
        t1 = datetime(2026, 12, 8, 10, 5, 1, 111111, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 8, 10, 5, 2, 999999, tzinfo=timezone.utc)
        b1 = discover_candidates("حريق الوراق", config=cfg, client=FakeClient(), now=t1)
        b2 = discover_candidates("حريق الوراق", config=cfg, client=FakeClient(), now=t2)
        self.assertEqual(len(calls), 1, "Second call within same hour must hit _SEARCH_CACHE")
        self.assertEqual(b1.cache_hits, 0)
        self.assertEqual(b2.cache_hits, 1)

    def test_newspaper_date_bounds_helper_filters_correctly(self):
        self.assertTrue(_within_date_bounds("2026-12-05T10:00:00Z", "2026-12-01T00:00:00Z", "2026-12-08T00:00:00Z"))
        self.assertFalse(_within_date_bounds("2026-11-01T10:00:00Z", "2026-12-01T00:00:00Z", "2026-12-08T00:00:00Z"))

    def test_oversized_cohere_segment_is_subchunked_with_overlap(self):
        long_text = " ".join(f"كلمة{i}" for i in range(550))
        segments = [{
            "sequence": 0,
            "start_ms": 0,
            "end_ms": 540_000,
            "discourse_role": "unknown",
            "speaker_label": None,
            "segment_text": long_text,
        }]
        chunks = build_transcript_chunks(1, "قناة", None, 10, segments, max_words_per_chunk=200)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual([c["chunk_index"] for c in chunks], [100, 101, 102, 103][: len(chunks)])
        self.assertTrue(all(c["evidence_start_ms"] == 0 and c["evidence_end_ms"] == 540_000 for c in chunks))

    def test_degenerate_youtube_caption_is_rejected_with_valid_provider_method(self):
        class DegenerateCaptionProvider:
            method = "youtube_caption"
            provider = "synthetic"

            def acquire(self, video):
                return AcquiredPublicTranscript(
                    text="موسيقى " * 40,
                    language="ar",
                    provenance="youtube_auto_caption",
                    segments=({"sequence": 0, "start_ms": 0, "end_ms": 5000, "text": "موسيقى " * 40, "speaker_label": None, "discourse_role": "unknown"},),
                    method="youtube_caption",
                    provider="synthetic",
                    source_url="https://www.youtube.com/watch?v=test-vid-01",
                    timestamps_available=True,
                )

        res = acquire_public_transcript(
            {"video_id": "test-vid-01"},
            providers=[DegenerateCaptionProvider()],
            allow_cohere=False,
        )
        self.assertEqual(res.status, "rejected")
        self.assertTrue(all(a.method != "validation" for a in res.attempts))

    def test_metadata_cache_fallback_respects_date_bounds(self):
        from unittest.mock import patch
        from src.youtube_on_demand_config import OnDemandDiscoveryConfig
        from src.youtube_on_demand_discovery import discover_candidates

        cfg = OnDemandDiscoveryConfig(
            enabled=True,
            max_queries=1,
            max_candidates=5,
            max_acquisitions=1,
            metadata_cache_fallback=True,
        )
        cached_rows = [
            {
                "video_id": "oldVid12345",
                "title": "فيديو قديم",
                "channel_name": "قناة",
                "published_at": "2024-01-10T10:00:00Z",
                "canonical_url": "https://www.youtube.com/watch?v=oldVid12345",
            },
            {
                "video_id": "newVid12345",
                "title": "فيديو حديث",
                "channel_name": "قناة",
                "published_at": "2026-12-08T10:00:00Z",
                "canonical_url": "https://www.youtube.com/watch?v=newVid12345",
            },
        ]
        import tempfile
        from pathlib import Path

        class _FakeClient:
            request_count = 0

            def request(self, *_args, **_kwargs):
                self.request_count += 1
                return {"items": []}

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "src.youtube_on_demand_discovery.search_cached_youtube_metadata", return_value=cached_rows
        ):
            batch = discover_candidates(
                "اياد الموجي",
                config=cfg,
                client=_FakeClient(),
                cache_dir=Path(tmpdir),
                published_after="2026-12-01T00:00:00Z",
                published_before="2026-12-08T23:59:59Z",
            )
        ids = [c.video_id for c in batch.candidates]
        self.assertIn("newVid12345", ids)
        self.assertNotIn("oldVid12345", ids)

    def test_gold_price_discovery_query_is_clean_even_with_empty_filtered_terms(self):
        from src.rag_evidence_assessment import QuestionTerms
        from src.youtube_on_demand_discovery import build_discovery_queries

        queries = build_discovery_queries(
            "ما أبرز ما تناولته قنوات الأخبار المصرية على يوتيوب عن أسعار الذهب؟",
            terms=QuestionTerms(),
            max_queries=2,
        )
        self.assertTrue(queries)
        self.assertEqual(queries[0], "أسعار الذهب اليوم في مصر عيار 21")


if __name__ == "__main__":
    unittest.main()
