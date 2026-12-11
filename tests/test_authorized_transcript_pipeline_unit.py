"""Offline parser and formatting tests; all transcript examples are synthetic."""
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.authorized_transcript_pipeline import build_transcript_chunks, get_cached_video, validate_reviewed_grant
from src.rag_engine import YOUTUBE_EVIDENCE_ONLY_SQL
from src.transcript_ingestion import normalize_transcript_text, parse_transcript_file


class LocalTranscriptTests(unittest.TestCase):
    def parse(self, suffix, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"fixture{suffix}"
            path.write_text(text, encoding="utf-8")
            return parse_transcript_file(path)

    def test_txt_timestamps_and_arabic_are_preserved(self):
        segments = self.parse(".txt", "00:00:01.000 --> 00:00:02.500\n\u0647\u0630\u0627 \u0646\u0635 \u0627\u062e\u062a\u0628\u0627\u0631\u064a\n")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].start_ms, 1000)
        self.assertEqual(segments[0].end_ms, 2500)
        self.assertEqual(segments[0].text, "\u0647\u0630\u0627 \u0646\u0635 \u0627\u062e\u062a\u0628\u0627\u0631\u064a")

    def test_srt_timestamps_and_adjacent_cue_grouping(self):
        content = ("1\n00:00:01,000 --> 00:00:01,500\n\u0627\u0644\u062e\u0628\u0631 \u0627\u0644\u0623\u0648\u0644\n\n"
                   "2\n00:00:01,700 --> 00:00:02,000\n\u0627\u0644\u062e\u0628\u0631 \u0627\u0644\u062b\u0627\u0646\u064a\n")
        segments = self.parse(".srt", content)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].end_ms, 2000)
        self.assertIn("\u0627\u0644\u062e\u0628\u0631 \u0627\u0644\u062b\u0627\u0646\u064a", segments[0].text)

    def test_vtt_timestamp_and_markup_normalization(self):
        segments = self.parse(".vtt", "WEBVTT\n\n00:01.200 --> 00:02.000\n<v \u0645\u0630\u064a\u0639>\u0645\u0630\u064a\u0639</v> \u0646\u0635 &amp; \u062a\u062c\u0631\u064a\u0628\u064a\n")
        self.assertEqual(segments[0].start_ms, 1200)
        self.assertIn("&", segments[0].text)
        self.assertEqual(segments[0].speaker_label, "\u0645\u0630\u064a\u0639")

    def test_arabic_normalization_keeps_letters_and_removes_markup(self):
        text = normalize_transcript_text("<b>\u0627\u0644\u0645\u062a\u0647\u0645\u0629</b> &amp; \u0627\u0644\u0634\u0647\u0648\u062f")
        self.assertEqual(text, "\u0627\u0644\u0645\u062a\u0647\u0645\u0629 & \u0627\u0644\u0634\u0647\u0648\u062f")

    def test_untimed_txt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.parse(".txt", "\u0646\u0635 \u0628\u062f\u0648\u0646 \u062a\u0648\u0642\u064a\u062a")

    def test_metadata_cache_lookup_requires_current_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "no current collected metadata"):
                get_cached_video("synthetic", cache_dir=Path(directory))

    def test_chunk_builder_marks_timestamped_transcript_evidence(self):
        chunks = build_transcript_chunks(12, "Synthetic Channel", None, 34, [{
            "sequence": 0, "start_ms": 1000, "end_ms": 2000,
            "discourse_role": "reporting", "speaker_label": "Synthetic speaker",
            "segment_text": "Synthetic transcript only",
        }])
        self.assertEqual(chunks[0]["chunk_type"], "transcript_evidence")
        self.assertEqual(chunks[0]["evidence_start_ms"], 1000)
        self.assertIn("Synthetic transcript only", chunks[0]["chunk_text"])

    def test_metadata_only_youtube_chunks_are_not_eligible_evidence(self):
        self.assertIn("ac.chunk_type = 'transcript_evidence'", YOUTUBE_EVIDENCE_ONLY_SQL)
        self.assertIn("ac.transcript_id IS NOT NULL", YOUTUBE_EVIDENCE_ONLY_SQL)

    def test_unreviewed_or_incomplete_grant_is_rejected(self):
        grant = {"authorization_status": "authorized", "reviewed_by": None,
                 "reviewed_at": None, "allowed_operations": ["retain", "embed", "retrieve", "display", "aggregate"],
                 "grant_reference": "synthetic", "granted_by": "Synthetic", "authorization_basis": "creator_supplied",
                 "license_reference": "synthetic", "authorization_evidence_url": "https://example.invalid/rights",
                 "retention_policy": "indefinite"}
        with self.assertRaisesRegex(PermissionError, "reviewer"):
            validate_reviewed_grant(grant)

    def test_grant_missing_rag_scope_is_rejected(self):
        grant = {"authorization_status": "authorized", "reviewed_by": "Reviewer",
                 "reviewed_at": datetime.now(timezone.utc), "allowed_operations": ["retain"],
                 "grant_reference": "synthetic", "granted_by": "Synthetic", "authorization_basis": "creator_supplied",
                 "license_reference": "synthetic", "authorization_evidence_url": "https://example.invalid/rights",
                 "retention_policy": "indefinite"}
        with self.assertRaisesRegex(PermissionError, "lacks required"):
            validate_reviewed_grant(grant)


if __name__ == "__main__":
    unittest.main()
