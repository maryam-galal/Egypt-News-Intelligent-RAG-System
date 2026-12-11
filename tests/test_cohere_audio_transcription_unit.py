"""Offline tests for the real Cohere v2 audio-transcription client.

The official endpoint is exercised only through an injected opener. No test
reads COHERE_API_KEY from the environment or makes a network request.
"""
import json
import tempfile
import unittest
import wave
from pathlib import Path
from urllib.error import HTTPError, URLError
from unittest.mock import Mock

from src.cohere_audio_transcription import (
    AudioChunk,
    CohereAudioClient,
    CohereAudioTranscriber,
    CohereAuthError,
    CohereConfig,
    CohereConfigurationError,
    CohereEmptyTranscriptError,
    CohereFileResult,
    CohereFileTooLargeError,
    CohereRateLimitError,
    CohereRequestError,
    CohereServiceUnavailableError,
    CohereTimeoutError,
    CohereTranscriptionError,
    wav_chunk,
)


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body = body
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit=-1):
        return self.body if limit < 0 else self.body[:limit]


def config(**overrides):
    values = {
        "api_key": "test-key",
        "model": "cohere-transcribe-arabic-07-2026",
        "language": "ar",
        "enabled": True,
        "endpoint": "https://api.cohere.com/v2/audio/transcriptions",
        "timeout_seconds": 30.0,
    }
    values.update(overrides)
    return CohereConfig(**values)


def write_wav(path: Path, duration_ms: int, framerate: int = 16000) -> None:
    frames = max(1, int(round(framerate * duration_ms / 1000)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(framerate)
        handle.writeframes(b"\x00\x00" * frames)


class CohereConfigTests(unittest.TestCase):
    def test_requested_environment_variables_are_supported(self):
        cfg = CohereConfig.from_env({
            "COHERE_API_KEY": "key",
            "COHERE_TRANSCRIPTION_MODEL": "custom-model",
            "COHERE_TRANSCRIPTION_LANGUAGE": "AR",
            "COHERE_TRANSCRIPTION_ENABLED": "true",
            "COHERE_TRANSCRIPTION_TIMEOUT_SECONDS": "9",
        })
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.api_key, "key")
        self.assertEqual(cfg.model, "custom-model")
        self.assertEqual(cfg.language, "ar")
        self.assertEqual(cfg.timeout_seconds, 9.0)

    def test_missing_key_disables_transcription_by_default(self):
        cfg = CohereConfig.from_env({})
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.model, "cohere-transcribe-arabic-07-2026")
        self.assertEqual(cfg.language, "ar")

    def test_explicit_false_overrides_a_present_key(self):
        cfg = CohereConfig.from_env({
            "COHERE_API_KEY": "key",
            "COHERE_TRANSCRIPTION_ENABLED": "false",
        })
        self.assertFalse(cfg.enabled)

    def test_validation_rejects_unsafe_or_incomplete_configuration(self):
        with self.assertRaisesRegex(CohereConfigurationError, "disabled"):
            config(enabled=False).validate()
        with self.assertRaisesRegex(CohereConfigurationError, "API_KEY"):
            config(api_key="").validate()
        with self.assertRaisesRegex(CohereConfigurationError, "HTTPS"):
            config(endpoint="http://api.cohere.com/v2/audio/transcriptions").validate()
        with self.assertRaisesRegex(CohereConfigurationError, "MODEL"):
            config(model="").validate()
        with self.assertRaisesRegex(CohereConfigurationError, "LANGUAGE"):
            config(language="").validate()


class CohereClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.audio = Path(self.temp.name) / "sample.wav"
        write_wav(self.audio, 1200)

    def tearDown(self):
        self.temp.cleanup()

    def test_arabic_success_sends_official_multipart_request(self):
        calls = []

        def opener(request, timeout):
            calls.append((request, timeout))
            return FakeResponse(json.dumps({"text": "  مرحبا بكم في النشرة  "}, ensure_ascii=False).encode("utf-8"))

        client = CohereAudioClient(config(timeout_seconds=17.5), opener=opener)
        result = client.transcribe_file(self.audio)
        request, timeout = calls[0]
        body = request.data
        self.assertEqual(request.full_url, "https://api.cohere.com/v2/audio/transcriptions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(timeout, 17.5)
        self.assertIn(b'name="model"', body)
        self.assertIn(b"cohere-transcribe-arabic-07-2026", body)
        self.assertIn(b'name="language"', body)
        self.assertIn(b"\r\nar\r\n", body)
        self.assertIn(b'name="file"; filename="sample.wav"', body)
        self.assertEqual(result.text, "مرحبا بكم في النشرة")
        self.assertEqual(result.language, "ar")
        self.assertEqual(result.status_code, 200)

    def test_empty_response_is_never_success(self):
        client = CohereAudioClient(
            config(), opener=lambda *a, **k: FakeResponse(b'{"text":"   "}')
        )
        with self.assertRaises(CohereEmptyTranscriptError):
            client.transcribe_file(self.audio)

    def test_missing_text_is_never_success(self):
        client = CohereAudioClient(
            config(), opener=lambda *a, **k: FakeResponse(b'{"language":"ar"}')
        )
        with self.assertRaises(CohereEmptyTranscriptError):
            client.transcribe_file(self.audio)

    def test_invalid_key_is_permanent(self):
        def opener(request, timeout):
            raise HTTPError(request.full_url, 401, "Unauthorized", {}, None)

        with self.assertRaises(CohereAuthError) as caught:
            CohereAudioClient(config(), opener=opener).transcribe_file(self.audio)
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(caught.exception.status_code, 401)

    def test_rate_limit_carries_retry_after_and_is_retryable(self):
        def opener(request, timeout):
            raise HTTPError(request.full_url, 429, "Too Many Requests", {"Retry-After": "7"}, None)

        with self.assertRaises(CohereRateLimitError) as caught:
            CohereAudioClient(config(), opener=opener).transcribe_file(self.audio)
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(caught.exception.retry_after, 7.0)
        self.assertEqual(caught.exception.status_code, 429)

    def test_server_unavailable_is_retryable(self):
        def opener(request, timeout):
            raise HTTPError(request.full_url, 503, "Unavailable", {}, None)

        with self.assertRaises(CohereServiceUnavailableError) as caught:
            CohereAudioClient(config(), opener=opener).transcribe_file(self.audio)
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(caught.exception.status_code, 503)

    def test_timeout_is_retryable(self):
        def opener(request, timeout):
            raise TimeoutError("synthetic timeout")

        with self.assertRaises(CohereTimeoutError) as caught:
            CohereAudioClient(config(), opener=opener).transcribe_file(self.audio)
        self.assertTrue(caught.exception.retryable)

    def test_connection_failure_is_retryable(self):
        def opener(request, timeout):
            raise URLError(ConnectionRefusedError("synthetic refusal"))

        with self.assertRaises(CohereServiceUnavailableError) as caught:
            CohereAudioClient(config(), opener=opener).transcribe_file(self.audio)
        self.assertTrue(caught.exception.retryable)

    def test_malformed_json_is_reported(self):
        client = CohereAudioClient(config(), opener=lambda *a, **k: FakeResponse(b"not-json"))
        with self.assertRaisesRegex(CohereTranscriptionError, "malformed JSON"):
            client.transcribe_file(self.audio)

    def test_non_object_json_is_reported(self):
        client = CohereAudioClient(config(), opener=lambda *a, **k: FakeResponse(b'["text"]'))
        with self.assertRaisesRegex(CohereTranscriptionError, "invalid response object"):
            client.transcribe_file(self.audio)

    def test_file_too_large_is_rejected_before_request(self):
        opener = Mock()
        with self.assertRaises(CohereFileTooLargeError):
            CohereAudioClient(config(max_file_bytes=10), opener=opener).transcribe_file(self.audio)
        opener.assert_not_called()

    def test_unsupported_format_is_rejected_before_request(self):
        opener = Mock()
        unsupported = Path(self.temp.name) / "sample.txt"
        unsupported.write_text("not audio", encoding="utf-8")
        with self.assertRaisesRegex(CohereRequestError, "unsupported audio format"):
            CohereAudioClient(config(), opener=opener).transcribe_file(unsupported)
        opener.assert_not_called()

    def test_empty_or_missing_file_is_rejected(self):
        opener = Mock()
        empty = Path(self.temp.name) / "empty.wav"
        empty.write_bytes(b"")
        with self.assertRaisesRegex(CohereRequestError, "empty"):
            CohereAudioClient(config(), opener=opener).transcribe_file(empty)
        with self.assertRaisesRegex(CohereRequestError, "does not exist"):
            CohereAudioClient(config(), opener=opener).transcribe_file(
                Path(self.temp.name) / "missing.wav"
            )
        opener.assert_not_called()


class FakeCohereClient:
    def __init__(self, responses=None, error=None):
        self.config = config()
        self._responses = list(responses or [])
        self._error = error
        self.calls = []

    def transcribe_file(self, path):
        self.calls.append(Path(path))
        if self._error is not None:
            raise self._error
        text = self._responses.pop(0) if self._responses else ""
        return CohereFileResult(text=text, language="ar", model=self.config.model)


class CohereTranscriberTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_multiple_chunks_are_combined_in_order_with_real_offsets(self):
        first = self.root / "chunk_000.wav"
        second = self.root / "chunk_001.wav"
        first.write_bytes(b"one")
        second.write_bytes(b"two")
        client = FakeCohereClient(["النص الأول", "النص الثاني"])
        result = CohereAudioTranscriber(client, max_retries=0).transcribe_chunks([
            AudioChunk(first, 0, 6000),
            AudioChunk(second, 6000, 9000),
        ])
        self.assertEqual(result.text, "النص الأول\nالنص الثاني")
        self.assertEqual(result.chunk_count, 2)
        self.assertEqual([segment["start_ms"] for segment in result.segments], [0, 6000])
        self.assertEqual([segment["end_ms"] for segment in result.segments], [6000, 9000])
        self.assertEqual([segment["sequence"] for segment in result.segments], [0, 1])
        self.assertEqual(result.provider, "cohere")

    def test_out_of_order_chunks_are_rejected(self):
        first = self.root / "chunk_000.wav"
        second = self.root / "chunk_001.wav"
        first.write_bytes(b"one")
        second.write_bytes(b"two")
        with self.assertRaisesRegex(CohereTranscriptionError, "chronological order"):
            CohereAudioTranscriber(FakeCohereClient(["one", "two"])).transcribe_chunks([
                AudioChunk(second, 6000, 9000),
                AudioChunk(first, 0, 6000),
            ])

    def test_empty_chunk_text_is_not_success(self):
        chunk = self.root / "chunk_000.wav"
        chunk.write_bytes(b"one")
        with self.assertRaises(CohereEmptyTranscriptError):
            CohereAudioTranscriber(FakeCohereClient(["   "])).transcribe_chunks([
                AudioChunk(chunk, 0, 1000)
            ])

    def test_retryable_error_is_retried_with_retry_after(self):
        chunk = self.root / "chunk_000.wav"
        chunk.write_bytes(b"one")
        client = FakeCohereClient(error=CohereRateLimitError("rate", retry_after=5.0))
        # Replace the permanent error with a one-shot retryable failure.
        calls = {"count": 0}

        def transcribe_file(path):
            calls["count"] += 1
            if calls["count"] == 1:
                raise CohereRateLimitError("rate", retry_after=5.0)
            return CohereFileResult(text="مرحبا", language="ar", model="m")

        client.transcribe_file = transcribe_file
        sleeps = []
        result = CohereAudioTranscriber(
            client, max_retries=2, retry_backoff_seconds=1.0, sleep=sleeps.append
        ).transcribe_chunks([AudioChunk(chunk, 0, 1000)])
        self.assertEqual(result.text, "مرحبا")
        self.assertEqual(result.retries_used, 1)
        self.assertEqual(sleeps, [5.0])
        self.assertEqual(calls["count"], 2)

    def test_permanent_error_is_not_retried(self):
        chunk = self.root / "chunk_000.wav"
        chunk.write_bytes(b"one")
        client = FakeCohereClient(error=CohereAuthError("bad key"))
        with self.assertRaises(CohereAuthError):
            CohereAudioTranscriber(client, max_retries=3, sleep=lambda _: None).transcribe_chunks([
                AudioChunk(chunk, 0, 1000)
            ])
        self.assertEqual(len(client.calls), 1)

    def test_no_chunks_is_rejected(self):
        with self.assertRaisesRegex(CohereTranscriptionError, "no audio chunks"):
            CohereAudioTranscriber(FakeCohereClient()).transcribe_chunks([])

    def test_wav_chunk_uses_real_duration(self):
        path = self.root / "chunk.wav"
        write_wav(path, 1500)
        chunk = wav_chunk(path, start_ms=250)
        self.assertEqual(chunk.start_ms, 250)
        self.assertEqual(chunk.end_ms, 1750)
        self.assertEqual(chunk.duration_ms, 1500)


if __name__ == "__main__":
    unittest.main()
