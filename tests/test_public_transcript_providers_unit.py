"""Offline tests for public publisher, YouTube, visible-UI, and audio providers.

No test performs network access. FFmpeg and yt-dlp are replaced with fakes that
write real PCM WAV files, so chunk ordering and duration logic is exercised.
"""
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.youtube_public_transcript import (
    PublisherTranscriptProvider,
    TranscriptUnavailable,
    YouTubeAudioDownloader,
    YouTubeCaptionProvider,
    YouTubeVisibleTranscriptProvider,
)


VIDEO = {
    "video_id": "public-video-01",
    "channel_id": "public-channel-01",
    "channel_title": "Synthetic Public Channel",
    "title": "Synthetic public video",
    "published_at": "2026-12-01T10:00:00Z",
    "original_url": "https://www.youtube.com/watch?v=public-video-01",
}


def write_wav(path: Path, duration_ms: int, framerate: int = 16000) -> None:
    frames = max(1, int(round(framerate * duration_ms / 1000)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(framerate)
        handle.writeframes(b"\x00\x00" * frames)


class FakeSnippet:
    def __init__(self, text: str, start: float, duration: float) -> None:
        self.text = text
        self.start = start
        self.duration = duration


class FakeTrack:
    def __init__(self, language_code: str, generated: bool, snippets, *,
                 fail_fetch: bool = False) -> None:
        self.language_code = language_code
        self.language = language_code
        self.is_generated = generated
        self._snippets = snippets
        self._fail_fetch = fail_fetch

    def fetch(self):
        if self._fail_fetch:
            raise RuntimeError("synthetic fetch failure")
        return list(self._snippets)


class FakeYouTubeApi:
    def __init__(self, tracks, *, fail_listing: bool = False) -> None:
        self._tracks = tracks
        self._fail_listing = fail_listing

    def list(self, video_id):
        if self._fail_listing:
            raise RuntimeError("synthetic listing failure")
        return list(self._tracks)


class PublisherProviderTests(unittest.TestCase):
    def test_missing_configuration_is_reported_without_fetching(self):
        with self.assertRaisesRegex(TranscriptUnavailable, "not configured"):
            PublisherTranscriptProvider(fetch_text=lambda *a, **k: self.fail("must not fetch")).acquire(VIDEO)

    def test_inline_timestamped_text_is_parsed_and_timed(self):
        video = {**VIDEO, "publisher_transcript_text": "00:00:01 مرحبا بالعالم\n00:00:05 نص ثانٍ"}
        result = PublisherTranscriptProvider(fetch_text=lambda *a, **k: self.fail("must not fetch")).acquire(video)
        self.assertEqual(result.method, "publisher_transcript")
        self.assertEqual(result.provenance, "publisher_public_transcript")
        self.assertEqual(result.language, "ar")
        self.assertTrue(result.timestamps_available)
        self.assertEqual(len(result.segments), 2)
        self.assertEqual(result.segments[0]["start_ms"], 1000)
        self.assertIn("مرحبا", result.text)

    def test_local_vtt_file_is_parsed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.vtt"
            path.write_text(
                "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nمرحبا\n\n"
                "00:00:06.000 --> 00:00:08.000\nبالعالم\n",
                encoding="utf-8",
            )
            result = PublisherTranscriptProvider().acquire({**VIDEO, "publisher_transcript_path": str(path)})
        self.assertEqual(len(result.segments), 2)
        self.assertEqual(result.segments[0]["start_ms"], 1000)
        self.assertEqual(result.segments[0]["end_ms"], 3000)

    def test_missing_local_file_is_unavailable(self):
        video = {**VIDEO, "publisher_transcript_path": "C:/does/not/exist.vtt"}
        with self.assertRaisesRegex(TranscriptUnavailable, "does not exist"):
            PublisherTranscriptProvider().acquire(video)

    def test_public_html_transcript_container_is_parsed(self):
        html = (
            "<html><body><article><div class='article-transcript'>"
            "00:00:01 افتتاح التقرير\n00:00:06 تفاصيل الواقعة"
            "</div></article></body></html>"
        )
        result = PublisherTranscriptProvider(fetch_text=lambda url, timeout=30: html).acquire(
            {**VIDEO, "publisher_transcript_url": "https://publisher.example.invalid/story"}
        )
        self.assertEqual(result.provider, "publisher_public_page")
        self.assertEqual(len(result.segments), 2)
        self.assertTrue(result.timestamps_available)

    def test_public_html_track_element_fetches_caption_file(self):
        page = (
            "<html><body><video><track kind='captions' "
            "src='https://publisher.example.invalid/captions.vtt'></video></body></html>"
        )
        captions = (
            "WEBVTT\n\n00:00:02.000 --> 00:00:04.000\nنص أول\n\n"
            "00:00:05.000 --> 00:00:08.000\nنص ثانٍ\n"
        )
        calls = []

        def fetch(url, timeout=30):
            calls.append(url)
            return captions if url.endswith(".vtt") else page

        result = PublisherTranscriptProvider(fetch_text=fetch).acquire(
            {**VIDEO, "publisher_transcript_url": "https://publisher.example.invalid/story"}
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(result.segments[0]["start_ms"], 2000)
        self.assertEqual(result.source_url, "https://publisher.example.invalid/captions.vtt")

    def test_page_without_transcript_is_unavailable(self):
        with self.assertRaisesRegex(TranscriptUnavailable, "no public transcript"):
            PublisherTranscriptProvider(fetch_text=lambda *a, **k: "<html><body>No captions</body></html>").acquire(
                {**VIDEO, "publisher_transcript_url": "https://publisher.example.invalid/story"}
            )

    def test_empty_transcript_container_is_unavailable(self):
        html = "<html><body><div class='transcript'>   </div></body></html>"
        with self.assertRaisesRegex(TranscriptUnavailable, "empty"):
            PublisherTranscriptProvider(fetch_text=lambda *a, **k: html).acquire(
                {**VIDEO, "publisher_transcript_url": "https://publisher.example.invalid/story"}
            )

    def test_fetch_failure_is_propagated_with_retry_flag(self):
        def fail(url, timeout=30):
            raise TranscriptUnavailable("HTTP 503", retryable=True)

        with self.assertRaises(TranscriptUnavailable) as caught:
            PublisherTranscriptProvider(fetch_text=fail).acquire(
                {**VIDEO, "publisher_transcript_url": "https://publisher.example.invalid/story"}
            )
        self.assertTrue(caught.exception.retryable)


class YouTubeCaptionProviderTests(unittest.TestCase):
    def test_manual_arabic_track_is_preferred_over_automatic_and_english(self):
        manual_ar = FakeTrack("ar", False, [
            FakeSnippet("مرحبا بالعالم", 0.0, 1.0),
            FakeSnippet("نص ثانٍ", 5.0, 2.0),
        ])
        auto_ar = FakeTrack("ar", True, [FakeSnippet("نص تلقائي", 0.0, 1.0)])
        manual_en = FakeTrack("en", False, [FakeSnippet("English text", 0.0, 1.0)])
        provider = YouTubeCaptionProvider(api_factory=lambda: FakeYouTubeApi([manual_en, auto_ar, manual_ar]))
        result = provider.acquire(VIDEO)
        self.assertEqual(result.language, "ar")
        self.assertEqual(result.provenance, "youtube_manual_caption")
        self.assertEqual(result.metadata["caption_kind"], "manual")
        self.assertEqual(len(result.segments), 2)
        self.assertEqual(result.segments[0]["start_ms"], 0)
        self.assertEqual(result.segments[1]["start_ms"], 5000)
        self.assertIn("مرحبا", result.text)

    def test_automatic_caption_is_labeled_as_auto(self):
        auto = FakeTrack("ar", True, [FakeSnippet("نص تلقائي", 0.0, 2.0)])
        result = YouTubeCaptionProvider(api_factory=lambda: FakeYouTubeApi([auto])).acquire(VIDEO)
        self.assertEqual(result.provenance, "youtube_auto_caption")
        self.assertEqual(result.metadata["caption_kind"], "auto")

    def test_english_manual_caption_is_supported_when_arabic_is_absent(self):
        auto_en = FakeTrack("en", True, [FakeSnippet("automatic english", 0.0, 1.0)])
        manual_en = FakeTrack("en", False, [FakeSnippet("manual english", 0.0, 1.0)])
        result = YouTubeCaptionProvider(
            api_factory=lambda: FakeYouTubeApi([auto_en, manual_en])
        ).acquire(VIDEO)
        self.assertEqual(result.language, "en")
        self.assertEqual(result.provenance, "youtube_manual_caption")
        self.assertEqual(result.metadata["caption_kind"], "manual")
        self.assertIn("manual english", result.text)

    def test_no_tracks_is_unavailable(self):
        with self.assertRaisesRegex(TranscriptUnavailable, "no public caption tracks"):
            YouTubeCaptionProvider(api_factory=lambda: FakeYouTubeApi([])).acquire(VIDEO)

    def test_listing_failure_is_retryable(self):
        with self.assertRaises(TranscriptUnavailable) as caught:
            YouTubeCaptionProvider(
                api_factory=lambda: FakeYouTubeApi([], fail_listing=True)
            ).acquire(VIDEO)
        self.assertTrue(caught.exception.retryable)
        self.assertIn("listing failed", str(caught.exception))

    def test_fetch_failure_is_retryable(self):
        track = FakeTrack("ar", True, [], fail_fetch=True)
        with self.assertRaises(TranscriptUnavailable) as caught:
            YouTubeCaptionProvider(api_factory=lambda: FakeYouTubeApi([track])).acquire(VIDEO)
        self.assertTrue(caught.exception.retryable)
        self.assertIn("fetch failed", str(caught.exception))

    def test_empty_caption_track_is_unavailable(self):
        track = FakeTrack("ar", True, [FakeSnippet("   ", 0.0, 1.0)])
        with self.assertRaisesRegex(TranscriptUnavailable, "contains no text"):
            YouTubeCaptionProvider(api_factory=lambda: FakeYouTubeApi([track])).acquire(VIDEO)

    def test_missing_video_id_is_rejected(self):
        with self.assertRaisesRegex(TranscriptUnavailable, "video_id is required"):
            YouTubeCaptionProvider(api_factory=lambda: FakeYouTubeApi([])).acquire({})


class VisibleTranscriptProviderTests(unittest.TestCase):
    def _page(self, track_payload, marker="ytInitialPlayerResponse"):
        import json

        return (
            "<html><script>var " + marker + " = "
            + json.dumps(track_payload, ensure_ascii=False)
            + ";</script></html>"
        )

    def test_visible_transcript_ui_json3_is_parsed(self):
        import json

        payload = {
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [{
                        "baseUrl": "https://www.youtube.com/api/timedtext?v=public-video-01&lang=ar",
                        "languageCode": "ar",
                        "kind": "asr",
                    }]
                }
            }
        }
        json3 = {
            "events": [
                {"tStartMs": 1000, "dDurationMs": 1500, "segs": [{"utf8": "مرحبا"}]},
                {"tStartMs": 5000, "dDurationMs": 2000, "segs": [{"utf8": "بالعالم"}]},
            ]
        }
        calls = []

        def fetch(url, timeout=30):
            calls.append(url)
            if "timedtext" in url:
                return json.dumps(json3, ensure_ascii=False)
            return self._page(payload)

        result = YouTubeVisibleTranscriptProvider(fetch_text=fetch).acquire(VIDEO)
        self.assertEqual(result.provider, "youtube_watch_page_transcript")
        self.assertEqual(result.provenance, "youtube_public_transcript_ui")
        self.assertEqual(len(result.segments), 2)
        self.assertEqual(result.segments[0]["start_ms"], 1000)
        self.assertEqual(result.segments[1]["start_ms"], 5000)
        self.assertTrue(any("fmt=json3" in url for url in calls))

    def test_initial_data_fallback_is_supported(self):
        import json

        payload = {
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [{
                        "baseUrl": "https://www.youtube.com/api/timedtext?v=public-video-01&lang=ar",
                        "languageCode": "ar",
                    }]
                }
            }
        }
        json3 = {"events": [{"tStartMs": 0, "dDurationMs": 1000, "segs": [{"utf8": "نص"}]}]}

        def fetch(url, timeout=30):
            return json.dumps(json3, ensure_ascii=False) if "timedtext" in url else self._page(payload, "ytInitialData")

        result = YouTubeVisibleTranscriptProvider(fetch_text=fetch).acquire(VIDEO)
        self.assertEqual(result.metadata["caption_kind"], "manual")
        self.assertEqual(len(result.segments), 1)

    def test_xml_timed_text_fallback_is_supported(self):
        payload = {
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [{
                        "baseUrl": "https://www.youtube.com/api/timedtext?v=public-video-01&lang=ar",
                        "languageCode": "ar",
                    }]
                }
            }
        }
        xml = (
            '<transcript><text start="1.5" dur="2.0">مرحبا</text>'
            '<text start="5.0" dur="1.5">بالعالم</text></transcript>'
        )

        def fetch(url, timeout=30):
            return xml if "timedtext" in url else self._page(payload)

        result = YouTubeVisibleTranscriptProvider(fetch_text=fetch).acquire(VIDEO)
        self.assertEqual(len(result.segments), 2)
        self.assertEqual(result.segments[0]["start_ms"], 1500)

    def test_watch_page_without_tracks_is_unavailable(self):
        with self.assertRaisesRegex(TranscriptUnavailable, "no transcript/caption tracks"):
            YouTubeVisibleTranscriptProvider(
                fetch_text=lambda *a, **k: "<html><script>var x = {};</script></html>"
            ).acquire(VIDEO)

    def test_track_without_base_url_is_unavailable(self):
        page = self._page({
            "captions": {"playerCaptionsTracklistRenderer": {"captionTracks": [{"languageCode": "ar"}]}}
        })
        with self.assertRaisesRegex(TranscriptUnavailable, "no URL"):
            YouTubeVisibleTranscriptProvider(fetch_text=lambda *a, **k: page).acquire(VIDEO)

    def test_empty_timed_text_is_unavailable(self):
        page = self._page({
            "captions": {
                "playerCaptionsTracklistRenderer": {
                    "captionTracks": [{
                        "baseUrl": "https://www.youtube.com/api/timedtext?v=public-video-01&lang=ar",
                        "languageCode": "ar",
                    }]
                }
            }
        })

        def fetch(url, timeout=30):
            return "<transcript></transcript>" if "timedtext" in url else page

        with self.assertRaisesRegex(TranscriptUnavailable, "no timed text"):
            YouTubeVisibleTranscriptProvider(fetch_text=fetch).acquire(VIDEO)


class AudioDownloaderTests(unittest.TestCase):
    def test_download_returns_public_audio_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            audio_dir = Path(directory)

            class FakeYDL:
                def __init__(self, options):
                    self.options = options

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def extract_info(self, url, download=True):
                    path = Path(self.options["outtmpl"].replace("%(id)s", "public-video-01").replace("%(ext)s", "webm"))
                    path.write_bytes(b"synthetic audio")
                    return {
                        "id": "public-video-01",
                        "title": "Synthetic public audio",
                        "duration": 12.5,
                        "webpage_url": url,
                        "ext": "webm",
                    }

                def prepare_filename(self, info):
                    return str(audio_dir / "public-video-01.webm")

            downloader = YouTubeAudioDownloader(audio_root=audio_dir, ydl_factory=FakeYDL)
            result = downloader.download(VIDEO, audio_dir)
        self.assertEqual(result.title, "Synthetic public audio")
        self.assertEqual(result.duration_seconds, 12.5)
        self.assertEqual(result.metadata["ext"], ".webm")
        self.assertGreater(result.metadata["filesize"], 0)

    def test_download_failure_is_retryable(self):
        class FailingYDL:
            def __init__(self, options):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                raise RuntimeError("synthetic download failure")

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TranscriptUnavailable) as caught:
                YouTubeAudioDownloader(audio_root=directory, ydl_factory=FailingYDL).download(
                    VIDEO, Path(directory)
                )
        self.assertTrue(caught.exception.retryable)
        self.assertIn("download failed", str(caught.exception))

    def test_download_without_a_file_is_unavailable(self):
        class EmptyYDL:
            def __init__(self, options):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download=True):
                return {"id": "public-video-01", "title": "empty"}

            def prepare_filename(self, info):
                return str(Path(tempfile.gettempdir()) / "missing-public-audio.webm")

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TranscriptUnavailable, "no file"):
                YouTubeAudioDownloader(audio_root=directory, ydl_factory=EmptyYDL).download(
                    VIDEO, Path(directory)
                )

    def test_split_to_wav_preserves_order_and_cumulative_offsets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.webm"
            source.write_bytes(b"source")
            destination = root / "chunks"

            def fake_run(command, capture_output=True, text=True, timeout=None, check=False):
                pattern = Path(command[-1])
                write_wav(pattern.parent / "chunk_000.wav", 2000)
                write_wav(pattern.parent / "chunk_001.wav", 1500)
                return SimpleNamespace(returncode=0, stderr="", stdout="")

            with patch("src.youtube_public_transcript.subprocess.run", side_effect=fake_run):
                chunks = YouTubeAudioDownloader(
                    audio_root=root, ffmpeg_binary="ffmpeg"
                ).split_to_wav(source, destination)
        self.assertEqual([(chunk.start_ms, chunk.end_ms) for chunk in chunks], [(0, 2000), (2000, 3500)])
        self.assertEqual([chunk.path.name for chunk in chunks], ["chunk_000.wav", "chunk_001.wav"])

    def test_split_rejects_chunk_over_the_cohere_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.webm"
            source.write_bytes(b"source")
            destination = root / "chunks"

            def fake_run(command, capture_output=True, text=True, timeout=None, check=False):
                chunk = Path(command[-1]).parent / "chunk_000.wav"
                write_wav(chunk, 1000)
                with open(chunk, "r+b") as handle:
                    handle.seek(25 * 1024 * 1024)
                    handle.write(b"\x00")
                return SimpleNamespace(returncode=0, stderr="", stdout="")

            with patch("src.youtube_public_transcript.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(TranscriptUnavailable, "25 MB"):
                    YouTubeAudioDownloader(
                        audio_root=root, ffmpeg_binary="ffmpeg"
                    ).split_to_wav(source, destination)

    def test_ffmpeg_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.webm"
            source.write_bytes(b"source")
            failed = SimpleNamespace(returncode=1, stderr="synthetic ffmpeg failure", stdout="")
            with patch("src.youtube_public_transcript.subprocess.run", return_value=failed):
                with self.assertRaisesRegex(TranscriptUnavailable, "FFmpeg audio conversion failed"):
                    YouTubeAudioDownloader(
                        audio_root=root, ffmpeg_binary="ffmpeg"
                    ).split_to_wav(source, root / "chunks")

    def test_ffmpeg_missing_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.webm"
            source.write_bytes(b"source")
            with patch("src.youtube_public_transcript.subprocess.run", side_effect=FileNotFoundError("ffmpeg")):
                with self.assertRaisesRegex(TranscriptUnavailable, "could not start"):
                    YouTubeAudioDownloader(
                        audio_root=root, ffmpeg_binary="ffmpeg"
                    ).split_to_wav(source, root / "chunks")


if __name__ == "__main__":
    unittest.main()
