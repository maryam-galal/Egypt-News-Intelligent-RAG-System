"""Offline transcript adapter tests with synthetic, non-published text only."""
import copy
import unittest
from datetime import datetime, timezone

from src.documents import PermissionOperation
from src.transcript_ingestion import (
    analyze_authorized_transcript,
    parse_authorized_transcript,
    persist_authorized_transcript,
    prepare_transcript_analysis,
)
from src.rag_engine import RAGResponseCache, _video_timestamp_url, hybrid_retrieve


NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def sample():
    return {
        "source": {
            "video_id": "synthetic-video-001",
            "original_url": "https://www.youtube.com/watch?v=synthetic-video-001",
            "title": "عنوان اختباري اصطناعي",
            "channel_name": "Synthetic Publisher",
            "channel_id": "synthetic-channel-001",
            "published_at": "2025-12-30T10:00:00+00:00",
        },
        "transcript": {
            "language": "ar",
            "provenance": "creator_provided_caption",
            "segments": [
                {"sequence": 0, "start_ms": 1200, "end_ms": 2200, "text": "نص عربي اصطناعي للاختبار", "speaker_label": "مذيع", "discourse_role": "reporting"},
                {"sequence": 1, "start_ms": 2300, "end_ms": 3100, "text": "تصريح تجريبي غير حقيقي", "speaker_label": "ضيف", "discourse_role": "interview"},
            ],
        },
        "authorization": {
            "status": "authorized", "basis": "creator_supplied", "grant_reference": "synthetic-grant-1",
            "granted_by": "Synthetic rights holder", "license_reference": "synthetic-license-1",
            "evidence_url": "https://example.invalid/authorization/synthetic-1",
            "retention_policy": "indefinite",
            "allowed_operations": ["retain", "analyze", "embed", "retrieve", "display", "aggregate"],
        },
    }


class TranscriptAdapterTests(unittest.TestCase):
    def parse(self, record=None):
        return parse_authorized_transcript(record or sample(), now=NOW)

    def test_authorized_synthetic_transcript_validates(self):
        bundle = self.parse()
        self.assertEqual(bundle.document.source_id, "synthetic-video-001")

    def test_unauthorized_status_rejected(self):
        row = sample(); row["authorization"]["status"] = "pending"
        with self.assertRaises(PermissionError): self.parse(row)

    def test_missing_rights_evidence_rejected(self):
        row = sample(); row["authorization"].pop("evidence_url")
        with self.assertRaises(PermissionError): self.parse(row)

    def test_video_id_must_match_original_url(self):
        row = sample(); row["source"]["video_id"] = "other"
        with self.assertRaises(ValueError): self.parse(row)

    def test_arabic_language_is_required(self):
        row = sample(); row["transcript"]["language"] = "en"
        with self.assertRaises(ValueError): self.parse(row)

    def test_other_documented_authorization_basis_is_supported(self):
        row = sample()
        row["transcript"]["provenance"] = "asr_from_authorized_audio"
        row["authorization"]["basis"] = "other_documented"
        self.assertEqual(self.parse(row).text.provenance.value, "asr_from_authorized_audio")

    def test_non_https_authorization_evidence_rejected(self):
        row = sample(); row["authorization"]["evidence_url"] = "http://example.invalid/evidence"
        with self.assertRaises(PermissionError): self.parse(row)

    def test_expired_authorization_rejected(self):
        row = sample(); row["authorization"]["expires_at"] = "2025-12-31T00:00:00+00:00"
        with self.assertRaises(PermissionError): self.parse(row)

    def test_out_of_order_segments_rejected(self):
        row = sample(); row["transcript"]["segments"].reverse()
        with self.assertRaises(ValueError): self.parse(row)

    def test_transcript_text_mismatch_rejected(self):
        row = sample(); row["transcript"]["text"] = "different text"
        with self.assertRaises(ValueError): self.parse(row)

    def test_analysis_payload_preserves_timestamp_role_and_speaker(self):
        payload = prepare_transcript_analysis(self.parse())
        self.assertIn("[1200-2200 ms][reporting][مذيع]", payload["article_text"])
        self.assertEqual(payload["channel_id"], "synthetic-channel-001")

    def test_analyzer_is_called_only_with_authorized_payload(self):
        seen = {}
        result = analyze_authorized_transcript(self.parse(), analyzer=lambda item: seen.update(item) or {"ok": True})
        self.assertTrue(result["ok"])
        self.assertEqual(seen["source_type"], "youtube")

    def test_missing_analyze_permission_blocks_analysis(self):
        row = sample(); row["authorization"]["allowed_operations"].remove("analyze")
        with self.assertRaises(PermissionError): prepare_transcript_analysis(self.parse(row))

    def test_persistence_refuses_non_disposable_database_name(self):
        bundle = self.parse()
        with self.assertRaisesRegex(ValueError, "test database"):
            persist_authorized_transcript(bundle, {}, db_config={"host":"127.0.0.1", "port":55440, "dbname":"configured_app", "user":"tester"}, retention_policy="indefinite")

    def test_existing_fixture_is_not_mutated_by_parser(self):
        row = sample(); untouched = copy.deepcopy(row)
        self.parse(row)
        self.assertEqual(row, untouched)

    def test_embed_and_retrieve_scopes_are_explicit(self):
        bundle = self.parse()
        self.assertTrue(bundle.grant.allows(PermissionOperation.EMBED, now=NOW))
        self.assertTrue(bundle.grant.allows(PermissionOperation.RETRIEVE, now=NOW))

    def test_timestamp_citation_retains_original_video_and_adds_offset(self):
        url = _video_timestamp_url("https://www.youtube.com/watch?v=synthetic-video-001", 1200)
        self.assertEqual(url, "https://www.youtube.com/watch?v=synthetic-video-001&t=1")

    def test_source_filter_rejects_unknown_types_before_database_access(self):
        with self.assertRaises(ValueError): hybrid_retrieve("synthetic", source_types=("third_party",))

    def test_response_cache_separates_source_filter_results(self):
        cache = RAGResponseCache()
        cache.set("سؤال", {"sources": ["video"]}, source_types=("youtube",))
        cache.set("سؤال", {"sources": ["paper"]}, source_types=("newspaper",))
        self.assertEqual(cache.get("سؤال", source_types=("youtube",))["sources"], ["video"])
        self.assertEqual(cache.get("سؤال", source_types=("newspaper",))["sources"], ["paper"])


if __name__ == "__main__":
    unittest.main()
