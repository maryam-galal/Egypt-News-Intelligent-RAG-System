"""Offline unit tests for Phase 1 spec compliance, consent, concurrency & security hardening."""
from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.cohere_audio_transcription import CohereConfig, CohereConfigurationError
from src.public_transcript_pipeline import (
    acquire_public_transcript,
    extract_video_id,
    run_public_acquisition,
)
from src.url_safety import UnsafeURLError, validate_public_http_url, validate_safe_subpath
from src.youtube_auto_config import AutoCollectionConfig
from src.youtube_consent import APPROVED, start_approval


class FailClosedAudioTests(unittest.TestCase):
    def test_cohere_config_fails_closed_even_when_api_key_is_set(self):
        cfg = CohereConfig.from_env({"COHERE_API_KEY": "secret-key"})
        self.assertFalse(cfg.enabled)

    def test_cohere_config_rejects_non_cohere_endpoint_host(self):
        cfg = CohereConfig(
            api_key="key",
            enabled=True,
            endpoint="https://evil.example.com/v2/audio/transcriptions",
        )
        with self.assertRaises(CohereConfigurationError):
            cfg.validate()

    def test_auto_collection_defaults_allow_cohere_false(self):
        cfg = AutoCollectionConfig.from_env({})
        self.assertFalse(cfg.allow_cohere)

    def test_public_pipeline_defaults_allow_cohere_and_keep_audio_false(self):
        acq_sig = inspect.signature(acquire_public_transcript)
        run_sig = inspect.signature(run_public_acquisition)
        self.assertIs(acq_sig.parameters["allow_cohere"].default, False)
        self.assertIs(run_sig.parameters["allow_cohere"].default, False)
        self.assertIs(run_sig.parameters["keep_audio"].default, False)


class UrlAndPathSafetyTests(unittest.TestCase):
    def test_blocks_unsafe_schemes_loopback_private_and_metadata_ips(self):
        for bad in (
            "file:///etc/passwd",
            "ftp://example.com/file",
            "http://127.0.0.1:8000/api",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "https://user:pass@example.com/",
        ):
            with self.assertRaises(UnsafeURLError, msg=f"Should reject {bad}"):
                validate_public_http_url(bad, resolve_dns=False)

    def test_domain_allowlist_enforced(self):
        self.assertEqual(
            validate_public_http_url(
                "https://www.youm7.com/story/123",
                allowed_domains=("youm7.com",),
                resolve_dns=False,
            ),
            "https://www.youm7.com/story/123",
        )
        with self.assertRaises(UnsafeURLError):
            validate_public_http_url(
                "https://evil.example.org/story/123",
                allowed_domains=("youm7.com",),
                resolve_dns=False,
            )

    def test_extract_video_id_rejects_windows_path_traversal(self):
        for bad in (r"..\..\Windows\System32", "../etc/passwd", "abc..def", "a\\b"):
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                extract_video_id(bad)
        self.assertEqual(extract_video_id("7lCnSmQBrD4"), "7lCnSmQBrD4")
        self.assertEqual(extract_video_id("pipeline-video-01"), "pipeline-video-01")

    def test_validate_safe_subpath_blocks_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "allowed"
            root.mkdir()
            inside = root / "ok.vtt"
            inside.write_text("WEBVTT", encoding="utf-8")
            self.assertEqual(validate_safe_subpath(inside, (root,)), inside.resolve())
            outside = Path(tmp) / "secret.txt"
            outside.write_text("secret", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_safe_subpath(outside, (root,))


class ConsentConcurrencyAndTimeNoticeTests(unittest.TestCase):
    def test_start_approval_spawns_one_worker_and_is_idempotent(self):
        spawned = []

        class FakeThread:
            def __init__(self, *args, **kwargs):
                spawned.append(kwargs)

            def start(self):
                pass

        # 1. The atomic approve-and-claim path starts exactly one worker.
        with patch(
            "src.youtube_consent._approve_and_claim",
            return_value=({"id": 7, "status": "processing"}, True, True),
        ), patch("src.youtube_consent.threading.Thread", FakeThread):
            res = start_approval("tok-1")
        self.assertEqual(len(spawned), 1)
        self.assertEqual(res["status"], "processing")

        spawned.clear()
        # 2. A repeated call for an already-running/completed operation is a
        #    no-op and does not start a second worker.
        with patch(
            "src.youtube_consent._approve_and_claim",
            return_value=({"id": 7, "status": "completed"}, False, False),
        ), patch("src.youtube_consent.threading.Thread", FakeThread):
            res2 = start_approval("tok-1")
        self.assertEqual(len(spawned), 0)
        self.assertEqual(res2["status"], "completed")

        spawned.clear()
        # 3. A legacy approved-but-not-started row is recovered by one atomic
        #    claim, so a crash cannot leave it permanently stuck.
        with patch(
            "src.youtube_consent._approve_and_claim",
            return_value=({"id": 8, "status": APPROVED}, False, False),
        ), patch("src.youtube_consent._mark_processing", return_value=True), \
             patch("src.youtube_consent._load_row", return_value={"id": 8, "status": "processing"}), \
             patch("src.youtube_consent.threading.Thread", FakeThread):
            res3 = start_approval("tok-2")
        self.assertEqual(len(spawned), 1)
        self.assertEqual(res3["status"], "processing")

        spawned.clear()
        # 4. If another caller won the claim, do not start a duplicate.
        with patch(
            "src.youtube_consent._approve_and_claim",
            return_value=({"id": 8, "status": APPROVED}, False, False),
        ), patch("src.youtube_consent._mark_processing", return_value=False), \
             patch("src.youtube_consent._load_row", return_value={"id": 8, "status": "processing"}), \
             patch("src.youtube_consent.threading.Thread", FakeThread):
            res4 = start_approval("tok-2")
        self.assertEqual(len(spawned), 0)
        self.assertEqual(res4["status"], "processing")

    def test_consent_messages_include_extra_time_warning(self):
        consent_src = Path("src/youtube_consent.py").read_text(encoding="utf-8")
        engine_src = Path("src/rag_engine.py").read_text(encoding="utf-8")
        app_js = Path("web/app.js").read_text(encoding="utf-8")
        self.assertIn("وقتًا أطول", consent_src)
        self.assertIn("وقتًا أطول", engine_src)
        self.assertIn("وقتًا أطول", app_js)


class ApiHardeningTests(unittest.TestCase):
    def test_redact_paths_handles_windows_and_posix(self):
        from api.app import _redact_paths

        self.assertEqual(_redact_paths(r"failed at E:\secret\dir\file.wav"), "failed at file.wav")
        self.assertEqual(_redact_paths("failed at /opt/airflow/project/file.wav"), "failed at file.wav")

    def test_date_window_422_runs_before_start_question_lease(self):
        from api.app import RagAskRequest, rag_ask
        from fastapi import HTTPException

        called = []
        req = RagAskRequest(
            question="أخبار مصر",
            conversation_id="11111111-1111-1111-1111-111111111111",
            request_id="22222222-2222-2222-2222-222222222222",
            date_preset="custom",
            date_from="2026-12-08",
            date_to="2026-12-01",
        )
        with patch("api.app.start_question", side_effect=lambda *a, **k: called.append(1)):
            with self.assertRaises(HTTPException) as ctx:
                rag_ask(req)
        self.assertEqual(ctx.exception.status_code, 422)
        self.assertEqual(called, [], "start_question must NOT be called before date validation")


if __name__ == "__main__":
    unittest.main()
