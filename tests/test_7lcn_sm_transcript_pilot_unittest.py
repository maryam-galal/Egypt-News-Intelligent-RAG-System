"""Regression checks for user-supplied 7lCnSmQBrD4 text; no live evidence writes."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.authorized_transcript_pipeline import get_cached_video, ingest_local_transcript
from src.transcript_ingestion import parse_transcript_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPT = PROJECT_ROOT / "data" / "youtube_transcripts" / "7lCnSmQBrD4.txt"
EXPECTED = """0 seconds:
تواصل فرق الهلال الاحمر المصري تدخلاتها الميدانيه لمسانده المصابين واسري الضحايا في حادث حريق الطريق الدائري بمنطقه

9 seconds:
الوراق حيث توجهت فرقه الاستجابه اثناء الطوارئ الى مستشفى بلاق العام ومستشفى بابا المركزي لتقديم اوجه الدعم اللازم

17 seconds:
للاهالي وال المتواجدين بمحيط المستشفيين وشملت التدخلات توزيع الوجبات ومياه الشرب

24 seconds:
على اسر المصابين في اطار جهود الهلال الاحمر المصري لتلبيه احتياجاتهم وتخفيف الاعباء عنهم خلال وجودهم بالمستشفيات

33 seconds:
لمتابعه ذويهم وفي سياق متصل اجرى فريق اداره الحاله زياره الى مستشفى اهل مصر

40 seconds:
للحروق لتقديم الدعم والمسانده الى جانب تقديم خدمات الدعم النفسي للاطفال ومساعدتهم على التعامل مع الاثار النفسيه

49 seconds:
للحادث"""


class WaaraqTranscriptPilotTests(unittest.TestCase):
    def test_file_preserves_exact_supplied_arabic_and_all_seven_offsets(self):
        content = TRANSCRIPT.read_text(encoding="utf-8").rstrip("\r\n")
        self.assertEqual(content, EXPECTED)
        self.assertEqual([line for line in content.splitlines() if line.endswith(" seconds:")], [
            "0 seconds:", "9 seconds:", "17 seconds:", "24 seconds:",
            "33 seconds:", "40 seconds:", "49 seconds:",
        ])
        self.assertFalse(content.endswith("S"))
        self.assertEqual(content.count("\n"), EXPECTED.count("\n"))

    def test_cache_maps_video_id_to_verified_metadata(self):
        video = get_cached_video("7lCnSmQBrD4")
        self.assertEqual(video["video_id"], "7lCnSmQBrD4")
        self.assertEqual(video["title"], "الهلال الأحمر المصري يواصل استجابته لحادث حريق الوراق ويمد خدمات الدعم الإنساني والنفسي")
        self.assertEqual(video["channel_title"], "eXtra news")
        self.assertEqual(video["published_at"], "2026-11-29T13:22:14Z")
        self.assertEqual(video["original_url"], "https://www.youtube.com/watch?v=7lCnSmQBrD4")

    def test_parser_preserves_start_only_source_without_inventing_end_times(self):
        segments = parse_transcript_file(TRANSCRIPT)
        self.assertEqual([segment.start_ms for segment in segments], [0, 9000, 17000, 24000, 33000, 40000, 49000])
        self.assertTrue(all(segment.end_ms is None for segment in segments))

    def test_missing_database_grant_blocks_ingestion_before_any_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            timed_test_file = Path(temp) / "synthetic-only.txt"
            timed_test_file.write_text(
                "00:00:00.000 --> 00:00:01.000\n\u0646\u0635 \u0639\u0631\u0628\u064a \u0627\u062e\u062a\u0628\u0627\u0631\u064a\n",
                encoding="utf-8",
            )
            connection = MagicMock()
            cursor = connection.cursor.return_value.__enter__.return_value
            cursor.fetchone.side_effect = [
                {"id": 71, "content_source_id": 9,
                 "original_url": "https://www.youtube.com/watch?v=7lCnSmQBrD4"},
                None,
            ]
            with patch("src.authorized_transcript_pipeline.psycopg2.connect", return_value=connection):
                with self.assertRaisesRegex(PermissionError, "no matching pre-existing permission grant"):
                    ingest_local_transcript("7lCnSmQBrD4", timed_test_file, "missing-grant")
            connection.commit.assert_not_called()
            connection.rollback.assert_called_once()
            self.assertEqual(cursor.execute.call_count, 2)


if __name__ == "__main__":
    unittest.main()
