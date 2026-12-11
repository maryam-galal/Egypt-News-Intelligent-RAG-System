"""Offline tests for start-only public YouTube transcript timestamps."""
import unittest
from pathlib import Path
from unittest.mock import patch

from src.authorized_transcript_pipeline import build_transcript_chunks
from src.documents import TextProvenance, TranscriptSegment
from src.rag_engine import retrieve_youtube_transcripts
from src.transcript_ingestion import parse_authorized_transcript, parse_transcript_file


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "youtube_transcripts" / "7lCnSmQBrD4.txt"


class StartOnlyTranscriptTests(unittest.TestCase):
    def test_supplied_pilot_preserves_offsets_arabic_and_null_ends(self):
        segments = parse_transcript_file(PILOT)
        self.assertEqual([s.start_ms for s in segments], [0, 9000, 17000, 24000, 33000, 40000, 49000])
        self.assertTrue(all(s.end_ms is None for s in segments))
        self.assertTrue(all(any("\u0600" <= c <= "\u06ff" for c in s.text) for s in segments))
        self.assertEqual(len(segments), 7)
        content = PILOT.read_text(encoding="utf-8")
        self.assertNotIn("\nS", content)

    def test_start_only_txt_does_not_merge_or_invent_end(self):
        segments = parse_transcript_file(PILOT)
        self.assertEqual(segments[0], TranscriptSegment(0, 0, None, segments[0].text))

    def test_invalid_or_negative_start_only_timestamp_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.txt"
            for text in ("-1 seconds: \u0646\u0635", "1 seconds:", "wat seconds: \u0646\u0635"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(ValueError):
                    parse_transcript_file(path)

    def test_public_ui_provenance_has_distinct_value(self):
        self.assertEqual(TextProvenance.PUBLIC_YOUTUBE_TRANSCRIPT_UI.value, "public_youtube_transcript_ui")

    def test_public_ui_provenance_still_requires_explicit_grant(self):
        from tests.test_transcript_ingestion_unittest import sample
        record = sample()
        record["transcript"]["provenance"] = "public_youtube_transcript_ui"
        record["authorization"]["basis"] = "other_documented"
        record["authorization"]["allowed_operations"].remove("retain")
        with self.assertRaises(PermissionError):
            parse_authorized_transcript(record)

    def test_chunk_keeps_missing_end_and_start_citation(self):
        chunk = build_transcript_chunks(1, "Channel", None, 2, [{
            "sequence": 0, "start_ms": 9000, "end_ms": None,
            "discourse_role": "reporting", "speaker_label": None,
            "segment_text": "\u0646\u0635 \u0639\u0631\u0628\u064a",
        }])[0]
        self.assertEqual(chunk["evidence_start_ms"], 9000)
        self.assertIsNone(chunk["evidence_end_ms"])
        self.assertIn("[9000-? ms]", chunk["chunk_text"])

    def test_retrieval_path_forces_youtube_and_filters_non_transcript_hits(self):
        valid = {"source_type": "youtube", "transcript_provenance": "public_youtube_transcript_ui",
                 "evidence_start_ms": 0, "source_id": "7lCnSmQBrD4", "canonical_url": "https://youtu.be/7lCnSmQBrD4"}
        invalid = {"source_type": "youtube", "transcript_provenance": None, "evidence_start_ms": None}
        with patch("src.rag_engine.hybrid_retrieve", return_value=[valid, invalid]) as retrieve:
            result = retrieve_youtube_transcripts("test", top_k=3)
        self.assertEqual(result, [valid])
        self.assertEqual(retrieve.call_args.kwargs["source_types"], ("youtube",))
        with self.assertRaises(ValueError):
            retrieve_youtube_transcripts("test", source_types=("newspaper", "youtube"))


if __name__ == "__main__":
    unittest.main()
