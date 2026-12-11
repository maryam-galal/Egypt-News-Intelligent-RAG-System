"""Offline Phase 2 tests: scoring, workflow, registry seed, and read-only API.

None of these tests contact YouTube, Cohere, or any transcription service. The
seed tests read the checked-in research CSV, and the API tests use a mocked
database connection and mocked read-only store functions.
"""
from __future__ import annotations

import sys
import unittest
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.youtube_acquisition_workflow import (
    REQUIRED_RAG_OPERATIONS,
    SourcePolicy,
    VideoObservation,
    WorkflowStatus,
    decide_acquisition,
    normalize_transcript_payload,
    select_source_policy,
)
from src.youtube_channel_scoring import (
    CRITERION_WEIGHTS,
    ChannelProfile,
    CriterionEvidence,
    classify_channel,
    detect_duplicate_channels,
    rank_channels,
    score_channel,
)
from src.youtube_registry_seed import build_seed_candidates
from src.youtube_registry_store import _merge_acquisition_rows

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def evidence(score: float, confidence: str = "medium") -> CriterionEvidence:
    return CriterionEvidence(
        score=score,
        rationale="Synthetic test evidence; no external observation.",
        evidence_urls=("https://example.test/evidence",),
        confidence=confidence,
    )


def make_profile(**overrides) -> ChannelProfile:
    base = {
        "candidate_key": "youtube:test-channel",
        "channel_name": "Synthetic Test Channel",
        "official_channel_url": "https://www.youtube.com/channel/UCtest",
        "channel_id": "UCtest",
        "organization_country": "Egypt",
        "language": "Arabic",
        "geographic_coverage": "Egypt",
        "source_type": "broadcaster",
        "verification_status": "candidate",
        "verification_tier": "research_only",
    }
    base.update(overrides)
    return ChannelProfile(**base)


def make_video(**overrides) -> VideoObservation:
    base = {
        "video_id": "synthetic-video-1",
        "title": "Synthetic test video",
        "channel_name": "Synthetic Test Channel",
        "channel_id": "UCtest",
    }
    base.update(overrides)
    return VideoObservation(**base)


def make_policy(**overrides) -> SourcePolicy:
    base = {
        "policy_reference": "TEST-POLICY-1",
        "channel_name": "Synthetic Test Channel",
        "channel_id": "UCtest",
        "policy_scope": "channel",
        "authorization_basis": "creator_supplied",
        "allowed_operations": tuple(sorted(REQUIRED_RAG_OPERATIONS)),
        "reviewer": "Synthetic Test Reviewer",
        "reviewed_at": NOW - timedelta(days=1),
        "evidence_url": "https://example.test/synthetic-grant",
        "status": "active",
    }
    base.update(overrides)
    return SourcePolicy(**base)


class ChannelScoringTests(unittest.TestCase):
    def test_all_seven_criteria_produce_a_full_coverage_score(self):
        scores = {
            name: evidence(100.0, "high") for name in CRITERION_WEIGHTS
        }
        result = score_channel(make_profile(scores=scores))
        self.assertEqual(result.weighted_score, 100.0)
        self.assertEqual(result.evidence_coverage, 1.0)
        self.assertEqual(result.missing_criteria, ())
        self.assertEqual(result.confidence, "high")

    def test_missing_criteria_are_renormalized_not_treated_as_zero(self):
        scores = {
            "egypt_relevance": evidence(80.0),
            "credibility": evidence(90.0),
            "publishing_activity": evidence(70.0),
            "arabic_relevance": evidence(100.0),
            "diversity": evidence(60.0),
        }
        result = score_channel(make_profile(scores=scores))
        expected = (
            80.0 * 0.25 + 90.0 * 0.20 + 70.0 * 0.15 + 100.0 * 0.10 + 60.0 * 0.10
        ) / 0.80
        self.assertAlmostEqual(result.weighted_score, round(expected, 2), places=2)
        self.assertEqual(result.evidence_coverage, 0.80)
        self.assertEqual(
            result.missing_criteria,
            ("original_reporting", "transcript_availability"),
        )
        payload = result.as_dict()
        self.assertEqual(payload["score_method"], "weighted_mean_of_available_criteria")
        self.assertEqual(payload["evidence_coverage"], 0.80)

    def test_no_evidence_returns_zero_and_lists_every_missing_criterion(self):
        result = score_channel(make_profile())
        self.assertEqual(result.weighted_score, 0.0)
        self.assertEqual(result.evidence_coverage, 0.0)
        self.assertEqual(set(result.missing_criteria), set(CRITERION_WEIGHTS))

    def test_verified_and_provisional_ranks_are_separate(self):
        verified = make_profile(
            candidate_key="youtube:verified",
            channel_name="Verified",
            verification_status="identity_verified",
            verification_tier="channel_id_verified",
            scores={"egypt_relevance": evidence(70.0)},
        )
        provisional = make_profile(
            candidate_key="youtube:provisional",
            channel_name="Provisional",
            verification_status="needs_review",
            verification_tier="research_only",
            scores={"egypt_relevance": evidence(95.0)},
        )
        ranked = rank_channels([verified, provisional])
        self.assertEqual([item.profile.channel_name for item in ranked], ["Provisional", "Verified"])
        self.assertEqual(ranked[0].rank, 1)
        self.assertIsNone(ranked[0].verified_rank)
        self.assertEqual(ranked[1].rank, 2)
        self.assertEqual(ranked[1].verified_rank, 1)

    def test_pan_arab_coverage_of_egypt_does_not_make_it_egyptian(self):
        profile = make_profile(
            organization_country="Qatar",
            geographic_coverage="Egypt and the Arab world",
            language="Arabic",
        )
        self.assertEqual(classify_channel(profile), "regional_arabic")
        profile.organization_country = "Egypt"
        self.assertEqual(classify_channel(profile), "egyptian")

    def test_duplicate_detection_covers_id_url_and_normalized_name(self):
        first = make_profile(candidate_key="a", channel_name="قناة الاخبار")
        second = make_profile(
            candidate_key="b",
            channel_name="قناة الإخبار",
            official_channel_url="http://youtube.com/channel/UCtest/",
        )
        groups = detect_duplicate_channels([first, second])
        reasons = {group.reason for group in groups}
        self.assertIn("same_channel_id", reasons)
        self.assertIn("same_official_url", reasons)


class AcquisitionWorkflowTests(unittest.TestCase):
    def test_unchecked_availability_stays_metadata_only(self):
        decision = decide_acquisition(make_video(), now=NOW)
        self.assertEqual(decision.status, WorkflowStatus.METADATA_ONLY)
        self.assertFalse(decision.cohere.ready)
        self.assertFalse(decision.cohere.service_called)

    def test_public_transcript_without_policy_goes_to_usage_review(self):
        decision = decide_acquisition(
            make_video(publisher_transcript_available=True), now=NOW
        )
        self.assertEqual(decision.status, WorkflowStatus.AWAITING_USAGE_REVIEW)
        self.assertIn("no_documented_source_policy", decision.reason)

    def test_missing_transcript_and_media_waits_for_media_permission(self):
        decision = decide_acquisition(
            make_video(publisher_transcript_available=False), now=NOW
        )
        self.assertEqual(decision.status, WorkflowStatus.AWAITING_MEDIA_PERMISSION)

    def test_authorized_media_without_processing_approval_is_blocked(self):
        decision = decide_acquisition(
            make_video(
                publisher_transcript_available=False,
                media_available=True,
                media_authorized=True,
                policy=make_policy(),
            ),
            now=NOW,
        )
        self.assertEqual(decision.status, WorkflowStatus.AWAITING_PROCESSING_APPROVAL)

    def test_fully_approved_processing_is_ready_for_cohere_but_not_called(self):
        decision = decide_acquisition(
            make_video(
                publisher_transcript_available=False,
                media_available=True,
                media_authorized=True,
                processing_job_approved=True,
                processing_service_approved=True,
                policy=make_policy(),
            ),
            now=NOW,
        )
        self.assertEqual(decision.status, WorkflowStatus.TRANSCRIPTION_REQUIRED)
        self.assertTrue(decision.cohere.ready)
        self.assertFalse(decision.cohere.service_called)

    def test_acquired_untimed_transcript_is_not_given_invented_offsets(self):
        decision = decide_acquisition(
            make_video(
                publisher_transcript_available=True,
                transcript_acquired=True,
                transcript_has_timestamps=False,
                transcript_indexed=True,
                policy=make_policy(),
            ),
            now=NOW,
        )
        self.assertEqual(decision.status, WorkflowStatus.INDEXED)
        self.assertEqual(decision.timestamp_mode, "video_link_only")

    def test_revoked_policy_rejects_the_video(self):
        decision = decide_acquisition(
            make_video(
                publisher_transcript_available=True,
                policy=make_policy(status="revoked"),
            ),
            now=NOW,
        )
        self.assertEqual(decision.status, WorkflowStatus.REJECTED)
        self.assertIn("source_policy_revoked", decision.reason)

    def test_expired_policy_requires_usage_review(self):
        decision = decide_acquisition(
            make_video(
                publisher_transcript_available=True,
                policy=make_policy(expires_at=NOW - timedelta(hours=1)),
            ),
            now=NOW,
        )
        self.assertEqual(decision.status, WorkflowStatus.AWAITING_USAGE_REVIEW)
        self.assertIn("source_policy_expired", decision.reason)

    def test_channel_policy_covers_multiple_videos(self):
        policy = make_policy()
        for video_id in ("video-a", "video-b"):
            decision = decide_acquisition(
                make_video(
                    video_id=video_id,
                    publisher_transcript_available=True,
                    policy=policy,
                ),
                now=NOW,
            )
            self.assertEqual(decision.status, WorkflowStatus.TRANSCRIPT_AVAILABLE)

    def test_video_policy_does_not_cover_another_video(self):
        policy = make_policy(policy_scope="video", video_id="video-a")
        decision = decide_acquisition(
            make_video(
                video_id="video-b",
                publisher_transcript_available=True,
                policy=policy,
            ),
            now=NOW,
        )
        self.assertEqual(decision.status, WorkflowStatus.AWAITING_USAGE_REVIEW)
        self.assertIn("source_policy_does_not_match_channel", decision.reason)

    def test_policy_selection_prefers_the_most_specific_active_policy(self):
        video = make_video(video_id="video-a")
        channel = make_policy(policy_reference="CHANNEL")
        exact = make_policy(
            policy_reference="VIDEO",
            policy_scope="video",
            video_id="video-a",
        )
        selected, reason = select_source_policy(
            [channel, exact],
            video,
            now=NOW,
        )
        self.assertEqual(reason, "matched_source_level_policy")
        self.assertEqual(selected.policy_reference, "VIDEO")

    def test_incomplete_operations_are_not_treated_as_authorization(self):
        policy = make_policy(allowed_operations=("retain", "analyze"))
        decision = decide_acquisition(
            make_video(
                publisher_transcript_available=True,
                policy=policy,
            ),
            now=NOW,
        )
        self.assertEqual(decision.status, WorkflowStatus.AWAITING_USAGE_REVIEW)
        self.assertIn("source_policy_operations_incomplete", decision.reason)

    def test_plain_text_transcript_is_marked_untimed(self):
        normalized = normalize_transcript_payload(
            {"text": "  نص تجريبي  "},
            access_route="publisher_transcript",
        )
        self.assertFalse(normalized.timestamps_available)
        self.assertEqual(len(normalized.segments), 1)
        self.assertIsNone(normalized.segments[0].start_ms)
        self.assertIn("no timestamps were invented", normalized.notes)

    def test_timed_transcript_preserves_supplied_offsets(self):
        normalized = normalize_transcript_payload(
            {
                "segments": [
                    {"sequence": 0, "start_ms": 0, "end_ms": 1500, "text": "أولاً"},
                    {"sequence": 1, "start_ms": 1500, "end_ms": 3000, "text": "ثانياً"},
                ]
            },
            access_route="youtube_caption",
        )
        self.assertTrue(normalized.timestamps_available)
        self.assertEqual([segment.start_ms for segment in normalized.segments], [0, 1500])

    def test_partial_timestamps_are_rejected(self):
        with self.assertRaises(ValueError):
            normalize_transcript_payload(
                {
                    "segments": [
                        {"start_ms": 0, "end_ms": 1000, "text": "أولاً"},
                        {"text": "ثانياً"},
                    ]
                },
                access_route="youtube_caption",
            )

    def test_timestamps_available_without_offsets_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_transcript_payload(
                {"text": "نص"},
                access_route="publisher_transcript",
                timestamps_available=True,
            )

    def test_authorized_record_uses_policy_grant_reference(self):
        normalized = normalize_transcript_payload(
            {"text": "نص تجريبي"},
            access_route="publisher_transcript",
        )
        record = normalized.to_authorized_record(
            video_id="video-a",
            original_url="https://www.youtube.com/watch?v=video-a",
            title="Synthetic",
            channel_name="Synthetic Test Channel",
            channel_id="UCtest",
            policy=make_policy(),
        )
        self.assertEqual(
            record["authorization"]["grant_reference"],
            "TEST-POLICY-1:video-a",
        )
        self.assertFalse(record["transcript"]["timestamps_available"])

    def test_revoked_policy_cannot_build_an_authorized_record(self):
        normalized = normalize_transcript_payload(
            {"text": "نص تجريبي"},
            access_route="publisher_transcript",
        )
        with self.assertRaises(PermissionError):
            normalized.to_authorized_record(
                video_id="video-a",
                original_url="https://www.youtube.com/watch?v=video-a",
                title="Synthetic",
                channel_name="Synthetic Test Channel",
                policy=make_policy(status="revoked"),
            )


class RegistrySeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidates = build_seed_candidates()
        cls.by_name = {item.profile.channel_name: item for item in cls.candidates}

    def test_research_inventory_is_fully_preserved(self):
        self.assertEqual(len(self.candidates), 52)
        keys = [item.profile.candidate_key for item in self.candidates]
        self.assertEqual(len(keys), len(set(keys)))

    def test_verified_count_is_honest_and_not_forced_to_fifty(self):
        verified = [
            item for item in self.candidates
            if item.profile.verification_status == "identity_verified"
        ]
        excluded = [
            item for item in self.candidates
            if item.profile.verification_status == "excluded"
        ]
        self.assertEqual(len(verified), 20)
        self.assertEqual(len(excluded), 4)
        self.assertTrue(all(item.profile.identity_evidence_url for item in verified))
        self.assertTrue(all(item.override.excluded_reason for item in excluded))

    def test_al_ahram_uses_publisher_id_not_conflicting_research_id(self):
        profile = self.by_name["Al Ahram"].profile
        self.assertEqual(profile.channel_id, "UCIqfXUG5dbM8iGINnqsdriQ")
        self.assertNotEqual(profile.channel_id, "UCqhZydcSkX5UGx1-zNwhGjw")
        self.assertTrue(profile.identity_evidence_url.startswith("https://www.ahram.org.eg"))

    def test_youm7_conflicting_research_id_is_not_carried_forward(self):
        profile = self.by_name["Youm7 / VideoYoum7"].profile
        self.assertEqual(profile.channel_id, "")
        self.assertEqual(profile.official_channel_url, "https://www.youtube.com/user/mubasheryoum7")
        self.assertEqual(profile.verification_status, "identity_verified")

    def test_extra_news_is_downgraded_from_verified(self):
        profile = self.by_name["eXtra News"].profile
        self.assertEqual(profile.verification_status, "needs_review")
        self.assertEqual(profile.verification_tier, "research_only")

    def test_every_scored_candidate_records_missing_criteria(self):
        for item in self.candidates:
            result = score_channel(item.profile)
            self.assertEqual(result.evidence_coverage, 0.80)
            self.assertEqual(
                result.missing_criteria,
                ("original_reporting", "transcript_availability"),
            )

    def test_verified_identifiers_do_not_collide(self):
        verified = [
            item for item in self.candidates
            if item.profile.verification_status == "identity_verified"
        ]
        ids = [item.profile.channel_id for item in verified if item.profile.channel_id]
        urls = [item.profile.official_channel_url for item in verified if item.profile.official_channel_url]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(urls), len(set(urls)))


class RegistryProjectionTests(unittest.TestCase):
    def test_stored_indexed_transcript_with_active_policy_is_indexed(self):
        policy_row = {
            "id": 1,
            "policy_reference": "TEST-POLICY-1",
            "channel_name": "Synthetic Test Channel",
            "channel_id": "UCtest",
            "policy_scope": "channel",
            "authorization_basis": "creator_supplied",
            "allowed_operations": list(REQUIRED_RAG_OPERATIONS),
            "retention_policy": "indefinite",
            "reviewer": "Synthetic Test Reviewer",
            "reviewed_at": NOW - timedelta(days=1),
            "evidence_url": "https://example.test/synthetic-grant",
            "status": "active",
        }
        stored = [{
            "video_id": "video-a",
            "title": "Synthetic acquired transcript",
            "channel_name": "Synthetic Test Channel",
            "channel_id": "UCtest",
            "published_at": "2026-11-30T10:00:00Z",
            "video_url": "https://www.youtube.com/watch?v=video-a",
            "publisher_transcript_available": True,
            "youtube_caption_available": False,
            "transcript_acquired": True,
            "transcript_provenance": "publisher_transcript",
            "transcript_has_timestamps": True,
            "transcript_indexed": True,
            "media_available": False,
            "media_authorized": False,
            "source_policy_id": 1,
            "status": "ready_for_rag",
        }]
        merged = _merge_acquisition_rows([], stored, [policy_row])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["status"], "indexed")
        self.assertTrue(merged[0]["indexed"])
        self.assertFalse(merged[0]["ready_for_rag"])
        self.assertEqual(merged[0]["timestamp_mode"], "segment_timestamps")
        self.assertEqual(merged[0]["acquisition_method"], "publisher_transcript")
        self.assertIn("cohere", merged[0])

    def test_stored_transcript_without_policy_is_not_ready(self):
        stored = [{
            "video_id": "video-b",
            "title": "Synthetic unlicensed transcript",
            "channel_name": "Synthetic Test Channel",
            "channel_id": "UCtest",
            "published_at": "2026-11-30T10:00:00Z",
            "video_url": "https://www.youtube.com/watch?v=video-b",
            "publisher_transcript_available": True,
            "youtube_caption_available": False,
            "transcript_acquired": True,
            "transcript_provenance": "publisher_transcript",
            "transcript_has_timestamps": True,
            "transcript_indexed": True,
            "media_available": False,
            "media_authorized": False,
            "source_policy_id": None,
            "status": "ready_for_rag",
        }]
        merged = _merge_acquisition_rows([], stored, [])
        self.assertEqual(merged[0]["status"], "awaiting_usage_review")
        self.assertFalse(merged[0]["ready_for_rag"])


class YoutubeRegistryApiTests(unittest.TestCase):
    def test_registry_route_combines_summary_gaps_and_channels(self):
        from fastapi.testclient import TestClient
        import api.app as app_module

        summary = {"total": 48, "verified": 20, "provisional": 28}
        gaps = {"target": 50, "total_candidates": 48, "gaps": []}
        channels = {"channels": [{"channel_name": "Synthetic"}], "total": 1}
        with (
            patch.object(app_module, "_get_conn", return_value=nullcontext(None)),
            patch.object(app_module, "youtube_channel_summary", return_value=summary),
            patch.object(app_module, "youtube_gap_report", return_value=gaps),
            patch.object(app_module, "list_youtube_channels", return_value=channels),
        ):
            response = TestClient(app_module.app).get("/api/youtube/registry?limit=3")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["summary"], summary)
        self.assertEqual(payload["gaps"], gaps)
        self.assertEqual(payload["channels"], channels["channels"])

    def test_missing_acquisition_detail_returns_404(self):
        from fastapi.testclient import TestClient
        import api.app as app_module

        with (
            patch.object(app_module, "_get_conn", return_value=nullcontext(None)),
            patch.object(app_module, "get_youtube_acquisition", return_value=None),
        ):
            response = TestClient(app_module.app).get("/api/youtube/acquisition/unknown")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()
