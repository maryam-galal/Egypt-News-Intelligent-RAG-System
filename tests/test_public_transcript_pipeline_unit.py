"""Offline orchestration tests for the public transcript priority chain."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.cohere_audio_transcription import (
    AudioChunk,
    CohereConfig,
    CohereFileResult,
    CohereServiceUnavailableError,
)
from src.public_transcript_pipeline import (
    acquire_public_transcript,
    run_public_acquisition,
    transcript_quality_issue,
)
from src.youtube_public_transcript import (
    AcquiredPublicTranscript,
    AudioBundle,
    TranscriptUnavailable,
)


VIDEO = {
    "video_id": "pipeline-video-01",
    "channel_id": "pipeline-channel-01",
    "channel_title": "Synthetic Pipeline Channel",
    "title": "Synthetic pipeline video",
    "published_at": "2026-12-01T10:00:00Z",
    "original_url": "https://www.youtube.com/watch?v=pipeline-video-01",
    "language": "ar",
}


def transcript(text="مرحبا بالعالم", *, provenance="youtube_manual_caption",
               method="youtube_caption", provider="synthetic",
               second_text="نص ثانٍ") -> AcquiredPublicTranscript:
    segments = (
        {"sequence": 0, "start_ms": 0, "end_ms": 3000, "text": text,
         "speaker_label": None, "discourse_role": "unknown"},
        {"sequence": 1, "start_ms": 3000, "end_ms": 6000, "text": second_text,
         "speaker_label": None, "discourse_role": "unknown"},
    )
    return AcquiredPublicTranscript(
        text=text + "\n" + second_text,
        language="ar",
        provenance=provenance,
        segments=segments,
        method=method,
        provider=provider,
        source_url=VIDEO["original_url"],
        timestamps_available=True,
        metadata={"caption_language": "ar", "caption_kind": "manual"},
    )


class SuccessProvider:
    method = "publisher_transcript"
    provider = "synthetic-publisher"

    def __init__(self, result=None):
        self._result = result or transcript()
        self.calls = 0

    def acquire(self, video):
        self.calls += 1
        return self._result


class FailingProvider:
    method = "youtube_caption"
    provider = "synthetic-youtube"

    def __init__(self, message="synthetic provider failure", retryable=False):
        self._message = message
        self._retryable = retryable
        self.calls = 0

    def acquire(self, video):
        self.calls += 1
        raise TranscriptUnavailable(self._message, retryable=self._retryable)


class FakeDownloader:
    provider = "synthetic-audio"

    def __init__(self, root: Path):
        self.root = root

    def acquire(self, video):
        chunks = (
            AudioChunk(self.root / "chunk_000.wav", 0, 6000),
            AudioChunk(self.root / "chunk_001.wav", 6000, 9000),
        )
        for chunk in chunks:
            chunk.path.write_bytes(b"audio")
        return AudioBundle(
            source_path=self.root / "source.webm",
            chunks=chunks,
            duration_seconds=9.0,
            audio_dir=self.root,
            metadata={"ext": ".webm"},
        )


class FakeCohereClient:
    def __init__(self, texts=None, error=None):
        self.config = CohereConfig(
            api_key="test-key",
            model="cohere-test-model",
            language="ar",
            enabled=True,
        )
        self._texts = list(texts or [])
        self._error = error
        self.calls = []

    def transcribe_file(self, path):
        self.calls.append(Path(path))
        if self._error is not None:
            raise self._error
        text = self._texts.pop(0) if self._texts else ""
        return CohereFileResult(text=text, language="ar", model=self.config.model)


def cohere_config():
    return CohereConfig(
        api_key="test-key",
        model="cohere-test-model",
        language="ar",
        enabled=True,
    )


class ProviderPriorityTests(unittest.TestCase):
    def test_publisher_success_stops_before_youtube(self):
        publisher = SuccessProvider(transcript(
            provenance="publisher_public_transcript", method="publisher_transcript"
        ))
        youtube = FailingProvider()
        result = acquire_public_transcript(
            VIDEO, providers=[publisher, youtube], allow_cohere=False
        )
        self.assertEqual(result.status, "transcript_available")
        self.assertEqual(result.method, "publisher_transcript")
        self.assertEqual(publisher.calls, 1)
        self.assertEqual(youtube.calls, 0)
        self.assertEqual([attempt.outcome for attempt in result.attempts], ["succeeded"])

    def test_provider_failure_does_not_abort_the_remaining_chain(self):
        publisher = FailingProvider("publisher is unavailable")
        youtube = SuccessProvider(transcript(provenance="youtube_auto_caption"))
        youtube.method = "youtube_caption"
        result = acquire_public_transcript(
            VIDEO, providers=[publisher, youtube], allow_cohere=False
        )
        self.assertEqual(result.status, "transcript_available")
        self.assertEqual(result.method, "youtube_caption")
        self.assertEqual([attempt.outcome for attempt in result.attempts], ["failed", "succeeded"])
        self.assertIn("publisher is unavailable", result.attempts[0].reason)

    def test_all_providers_fail_and_cohere_disabled(self):
        result = acquire_public_transcript(
            VIDEO,
            providers=[FailingProvider("publisher missing"), FailingProvider("youtube missing")],
            allow_cohere=False,
        )
        self.assertEqual(result.status, "transcription_required")
        self.assertEqual(result.error, "cohere_transcription_disabled")
        self.assertEqual([attempt.outcome for attempt in result.attempts], ["failed", "failed", "skipped"])
        self.assertEqual(result.attempts[-1].reason, "cohere_transcription_disabled")

    def test_cohere_enabled_without_key_is_skipped(self):
        result = acquire_public_transcript(
            VIDEO,
            providers=[FailingProvider("no captions")],
            cohere_config=CohereConfig(api_key="", enabled=True),
            allow_cohere=True,
        )
        self.assertEqual(result.status, "transcription_required")
        self.assertEqual(result.error, "cohere_api_key_missing")
        self.assertEqual(result.attempts[-1].reason, "cohere_api_key_missing")

    def test_unsupported_language_is_rejected(self):
        publisher = SuccessProvider(transcript(
            text="zzzz", second_text="yyyy", provenance="publisher_public_transcript",
            method="publisher_transcript",
        ))
        result = acquire_public_transcript(VIDEO, providers=[publisher], allow_cohere=False)
        self.assertEqual(result.status, "rejected")
        self.assertIn("neither Arabic nor English", result.status_reason)


class CohereOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_public_audio_transcript_is_normalized_as_asr_provenance(self):
        client = FakeCohereClient(["مرحبا بالعالم", "نص ثانٍ"])
        result = acquire_public_transcript(
            VIDEO,
            providers=[],
            cohere_config=cohere_config(),
            cohere_client=client,
            audio_downloader=FakeDownloader(self.root),
            allow_cohere=True,
        )
        self.assertEqual(result.status, "transcript_available")
        self.assertEqual(result.method, "cohere")
        self.assertEqual(result.provider, "cohere")
        self.assertEqual(result.provenance, "asr_from_public_audio")
        self.assertEqual(result.language, "ar")
        self.assertEqual(result.segment_count, 2)
        self.assertTrue(result.timestamps_available)
        self.assertTrue(result.audio_retained)
        self.assertEqual(result.audio_path, str(self.root))
        self.assertEqual(len(client.calls), 2)

    def test_keep_audio_false_deletes_temporary_audio(self):
        client = FakeCohereClient(["مرحبا بالعالم", "نص ثانٍ"])
        result = acquire_public_transcript(
            VIDEO,
            providers=[],
            cohere_config=cohere_config(),
            cohere_client=client,
            audio_downloader=FakeDownloader(self.root),
            allow_cohere=True,
            keep_audio=False,
        )
        self.assertEqual(result.status, "transcript_available")
        self.assertFalse(result.audio_retained)
        self.assertEqual(result.audio_path, "")
        self.assertFalse(self.root.exists())

    def test_retryable_cohere_failure_retains_audio_and_reports_retry(self):
        client = FakeCohereClient(error=CohereServiceUnavailableError("synthetic outage"))
        result = acquire_public_transcript(
            VIDEO,
            providers=[],
            cohere_config=cohere_config(),
            cohere_client=client,
            audio_downloader=FakeDownloader(self.root),
            allow_cohere=True,
            max_retries=0,
        )
        self.assertEqual(result.status, "transcription_required")
        self.assertTrue(result.audio_retained)
        self.assertEqual(result.audio_path, str(self.root))
        self.assertIn("outage", result.error)
        self.assertEqual(result.attempts[-1].method, "cohere")
        self.assertTrue(result.attempts[-1].metadata["retryable"])

    def test_empty_cohere_text_is_not_reported_as_success(self):
        client = FakeCohereClient(["   ", "   "])
        result = acquire_public_transcript(
            VIDEO,
            providers=[],
            cohere_config=cohere_config(),
            cohere_client=client,
            audio_downloader=FakeDownloader(self.root),
            allow_cohere=True,
        )
        self.assertNotEqual(result.status, "transcript_available")
        self.assertEqual(result.status, "transcription_required")
        self.assertIn("no text", result.error.lower())

    def test_audio_download_failure_does_not_abort_with_retryable_status(self):
        class FailingDownloader:
            provider = "synthetic-audio"

            def acquire(self, video):
                raise TranscriptUnavailable("synthetic audio failure", retryable=True)

        result = acquire_public_transcript(
            VIDEO,
            providers=[],
            cohere_config=cohere_config(),
            cohere_client=FakeCohereClient(["مرحبا"]),
            audio_downloader=FailingDownloader(),
            allow_cohere=True,
        )
        self.assertEqual(result.status, "transcription_required")
        self.assertFalse(result.audio_retained)
        self.assertIn("audio_acquisition_failed", result.attempts[-1].reason)

    def test_degenerate_cohere_text_is_rejected(self):
        repeated = "إيه " * 80
        result = acquire_public_transcript(
            VIDEO,
            providers=[],
            cohere_config=cohere_config(),
            cohere_client=FakeCohereClient([repeated, repeated]),
            audio_downloader=FakeDownloader(self.root),
            allow_cohere=True,
        )
        self.assertEqual(result.status, "rejected")
        self.assertIn("degenerate", result.status_reason)
        self.assertFalse(result.rag_available)


class TranscriptQualityTests(unittest.TestCase):
    def test_speaker_tags_only_are_rejected(self):
        self.assertIn("no spoken words", transcript_quality_issue("[SpeakerB]") or "")

    def test_repeated_phrase_is_rejected(self):
        self.assertIn("degenerate", transcript_quality_issue("إيه " * 60) or "")

    def test_music_only_is_rejected(self):
        self.assertIn("no usable speech", transcript_quality_issue("موسيقي موسيقى") or "")

    def test_normal_news_text_passes(self):
        text = (
            "قال المتحدث باسم وزارة الصحة إن إمدادات الوقود توقفت عن مستشفيات "
            "قطاع غزة اليوم مما يهدد الخدمات الصحية والعمليات الجراحية."
        )
        self.assertIsNone(transcript_quality_issue(text))


class RunAcquisitionTests(unittest.TestCase):
    def test_persistence_failure_is_isolated_and_recorded(self):
        with patch("src.public_transcript_pipeline.persist_public_transcript",
                   side_effect=RuntimeError("synthetic persistence failure")), \
             patch("src.public_transcript_pipeline.record_acquisition_failure") as record:
            result = run_public_acquisition(
                VIDEO["video_id"],
                metadata_resolver=lambda _video_id: dict(VIDEO),
                providers=[SuccessProvider()],
                allow_cohere=False,
                persist=True,
            )
        self.assertEqual(result["status"], "rejected")
        self.assertIn("transcript_persistence_failed", result["error"])
        record.assert_called_once()
        self.assertEqual(record.call_args.kwargs["status"], "rejected")

    def test_failed_acquisition_records_status_without_a_transcript(self):
        with patch("src.public_transcript_pipeline.record_acquisition_failure") as record:
            result = run_public_acquisition(
                VIDEO["video_id"],
                metadata_resolver=lambda _video_id: dict(VIDEO),
                providers=[FailingProvider("no public route")],
                allow_cohere=False,
                persist=True,
            )
        self.assertEqual(result["status"], "transcription_required")
        self.assertIsNone(result["transcript"])
        record.assert_called_once()
        self.assertEqual(record.call_args.kwargs["status"], "transcription_required")


if __name__ == "__main__":
    unittest.main()
