"""Offline acquisition-state and mocked Cohere adapter tests; never calls networks."""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from unittest.mock import Mock

from src.cohere_transcription_adapter import (
    CohereTranscriptionAdapter,
    CohereTranscriptionError,
    TranscriptTimestampsUnavailable,
)
from src.youtube_transcript_acquisition import (
    AcquisitionStatus,
    assess_transcript_availability,
    load_cached_videos,
)


VIDEO = {
    "video_id": "synthetic-video-01", "channel_id": "synthetic-channel",
    "channel_title": "Synthetic News", "title": "Synthetic title",
    "published_at": "2026-11-29T10:00:00Z",
    "original_url": "https://www.youtube.com/watch?v=synthetic-video-01",
}


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit=-1):
        return self.body[:limit]


class AcquisitionAssessmentTests(unittest.TestCase):
    def test_cached_metadata_is_metadata_only_until_availability_is_checked(self):
        result = assess_transcript_availability(VIDEO)
        self.assertEqual(result.status, AcquisitionStatus.METADATA_ONLY)
        self.assertFalse(result.availability_checked)
        self.assertIsNone(result.transcript_available)
        self.assertFalse(result.reuse_permission_verified)

    def test_public_transcript_does_not_establish_reuse_permission(self):
        result = assess_transcript_availability(VIDEO, public_transcript_visible=True)
        self.assertEqual(result.status, AcquisitionStatus.TRANSCRIPT_AVAILABLE_BUT_REUSE_UNVERIFIED)
        self.assertFalse(result.reuse_permission_verified)

    def test_official_tracks_distinguish_arabic_asr_from_other_tracks(self):
        result = assess_transcript_availability(VIDEO, official_caption_tracks=[
            {"snippet": {"language": "ar", "trackKind": "asr"}},
            {"snippet": {"language": "en", "trackKind": "standard"}},
        ])
        self.assertEqual(result.status, AcquisitionStatus.TRANSCRIPT_ACQUISITION_BLOCKED)
        self.assertTrue(result.arabic_track_available)
        self.assertEqual(result.manual_or_auto, "automatically_generated")

    def test_official_api_download_requires_explicit_permission(self):
        tracks = [{"languageCode": "ar", "trackKind": "standard"}]
        blocked = assess_transcript_availability(VIDEO, official_caption_tracks=tracks)
        self.assertEqual(blocked.status, AcquisitionStatus.TRANSCRIPT_ACQUISITION_BLOCKED)
        allowed_to_download = assess_transcript_availability(
            VIDEO, official_caption_tracks=tracks, official_download_permission=True,
            reuse_permission_documented=True,
        )
        self.assertEqual(allowed_to_download.status, AcquisitionStatus.TRANSCRIPT_AVAILABLE_OFFICIAL_API)
        self.assertTrue(allowed_to_download.reuse_permission_verified)

    def test_no_tracks_after_an_official_check_reports_unavailable(self):
        result = assess_transcript_availability(VIDEO, official_caption_tracks=[])
        self.assertEqual(result.status, AcquisitionStatus.TRANSCRIPT_UNAVAILABLE)

    def test_cache_listing_is_local_current_and_sorted(self):
        with tempfile.TemporaryDirectory() as directory:
            now = datetime(2026, 11, 30, tzinfo=timezone.utc)
            rows = {"old": {**VIDEO, "video_id": "old", "published_at": "2026-11-28T00:00:00Z",
                            "expires_at": "2026-12-01T00:00:00Z"},
                    "new": {**VIDEO, "video_id": "new", "published_at": "2026-11-29T00:00:00Z",
                            "expires_at": "2026-12-01T00:00:00Z"},
                    "expired": {**VIDEO, "video_id": "expired", "expires_at": "2026-11-29T00:00:00Z"}}
            Path(directory, "cache.json").write_text(json.dumps({"channel_title": "Synthetic", "videos": rows}), encoding="utf-8")
            result = load_cached_videos(Path(directory), now=now)
        self.assertEqual([row["video_id"] for row in result], ["new", "old"])


class CohereAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.file = Path(self.temp.name) / "synthetic.wav"
        self.file.write_bytes(b"synthetic-media")

    def tearDown(self):
        self.temp.cleanup()

    def adapter(self, opener=None, **kwargs):
        return CohereTranscriptionAdapter("http://127.0.0.1:8002/transcribe", enabled=True,
                                          opener=opener, **kwargs)

    def approved(self):
        return {"job_approved": True, "media_authorized": True, "service_approved": True}

    def test_disabled_or_unapproved_jobs_never_call_opener(self):
        opener = Mock()
        disabled = CohereTranscriptionAdapter("http://127.0.0.1/transcribe", opener=opener)
        with self.assertRaisesRegex(PermissionError, "disabled"):
            disabled.transcribe(self.file, **self.approved())
        with self.assertRaisesRegex(PermissionError, "all required"):
            self.adapter(opener).transcribe(self.file)
        opener.assert_not_called()

    def test_request_is_multipart_and_response_is_preserved(self):
        response = {"text": "\u0646\u0635 \u0639\u0631\u0628\u064a \u0627\u062e\u062a\u0628\u0627\u0631\u064a",
                    "language": "ar", "duration_s": 12.5, "engine": "cohere", "seconds": 3.2}
        calls = []
        def opener(request, timeout):
            calls.append((request, timeout))
            return FakeResponse(json.dumps(response, ensure_ascii=False).encode("utf-8"))
        result = self.adapter(opener, timeout_seconds=77).transcribe(self.file, max_seconds=60, **self.approved())
        request, timeout = calls[0]
        body = request.data
        self.assertEqual(request.get_method(), "POST")
        self.assertIn(b"multipart/form-data", request.get_header("Content-type").encode())
        for value in (b'name="file"', b'name="engine"', b'cohere', b'name="language"', b'\r\nar\r\n',
                      b'name="max_seconds"', b'\r\n60\r\n', b"synthetic-media"):
            self.assertIn(value, body)
        self.assertEqual(timeout, 77)
        self.assertEqual(result.text, response["text"])
        self.assertEqual(result.duration_s, 12.5)
        with self.assertRaises(TranscriptTimestampsUnavailable):
            result.to_ingestion_segments()

    def test_file_format_size_and_duration_are_validated_before_request(self):
        opener = Mock()
        with self.assertRaisesRegex(ValueError, "max_seconds"):
            self.adapter(opener).transcribe(self.file, max_seconds=3601, **self.approved())
        with self.assertRaisesRegex(ValueError, "size"):
            self.adapter(opener, max_file_bytes=2).transcribe(self.file, **self.approved())
        bad_file = Path(self.temp.name) / "synthetic.exe"
        bad_file.write_bytes(b"data")
        with self.assertRaisesRegex(ValueError, "format"):
            self.adapter(opener).transcribe(bad_file, **self.approved())
        opener.assert_not_called()

    def test_malformed_or_non_arabic_responses_are_rejected(self):
        with self.assertRaisesRegex(CohereTranscriptionError, "malformed JSON"):
            self.adapter(lambda *a, **k: FakeResponse(b"not json")).transcribe(self.file, **self.approved())
        payload = {"text": "hello", "language": "en", "duration_s": 2, "engine": "cohere", "seconds": 1}
        with self.assertRaisesRegex(CohereTranscriptionError, "Arabic"):
            self.adapter(lambda *a, **k: FakeResponse(json.dumps(payload).encode())).transcribe(self.file, **self.approved())

    def test_service_duration_must_not_exceed_requested_limit(self):
        payload = {"text": "\u0646\u0635", "language": "ar", "duration_s": 61, "engine": "cohere", "seconds": 1}
        with self.assertRaisesRegex(CohereTranscriptionError, "duration limit"):
            self.adapter(lambda *a, **k: FakeResponse(json.dumps(payload).encode())).transcribe(
                self.file, max_seconds=60, **self.approved())

    def test_timeout_connection_and_http_errors_are_sanitized(self):
        cases = [
            (TimeoutError("secret path"), "timed out"),
            (URLError("secret endpoint detail"), "connection failed"),
            (HTTPError("http://internal", 400, "bad request", {}, None), "HTTP 400"),
            (HTTPError("http://internal", 422, "ffmpeg error", {}, None), "HTTP 422"),
            (HTTPError("http://internal", 500, "model error", {}, None), "HTTP 500"),
        ]
        for exception, expected in cases:
            with self.subTest(expected=expected):
                def fail(*args, error=exception, **kwargs):
                    raise error
                with self.assertRaisesRegex(CohereTranscriptionError, expected) as caught:
                    self.adapter(fail).transcribe(self.file, **self.approved())
                self.assertNotIn("secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
