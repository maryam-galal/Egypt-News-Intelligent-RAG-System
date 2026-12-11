"""Automate transcript acquisition for one video without hidden network calls.

Priority: publisher transcript -> YouTube transcript/caption -> approved Cohere
transcription. Only explicitly supplied local files or an explicitly enabled
Cohere endpoint are used. Acquisition never grants usage permission.

Examples:
  python scripts/youtube_acquire_transcript.py --video-id 7lCnSmQBrD4 \
      --youtube-transcript-file data/youtube_transcripts/7lCnSmQBrD4.txt \
      --stage-demo --json-out test_artifacts/youtube_demo/phase3/pilot_acquisition.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.authorized_transcript_pipeline import get_cached_video  # noqa: E402
from src.db_loader import get_db_config  # noqa: E402
from src.transcript_acquisition_runner import (  # noqa: E402
    AcquisitionMethod,
    CohereMediaAdapter,
    LocalTranscriptAdapter,
    acquire_video_transcript,
)
from src.transcript_validation import report_markdown, validate_transcript_file  # noqa: E402
from src.youtube_acquisition_workflow import SourcePolicy  # noqa: E402
from src.youtube_transcript_staging import stage_acquisition_outcome  # noqa: E402


def _load_policy(reference: str) -> SourcePolicy | None:
    if not reference:
        return None
    import psycopg2
    from psycopg2.extras import RealDictCursor

    conn = psycopg2.connect(**get_db_config(), cursor_factory=RealDictCursor, connect_timeout=10)
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.youtube_source_policies') AS present")
            if not cur.fetchone()["present"]:
                return None
            cur.execute("SELECT * FROM youtube_source_policies WHERE policy_reference=%s", (reference,))
            row = cur.fetchone()
    finally:
        conn.close()
    if not row:
        raise SystemExit(f"policy not found: {reference}")
    return SourcePolicy(
        policy_reference=str(row["policy_reference"]),
        channel_name=str(row["channel_name"]),
        channel_id=str(row.get("channel_id") or ""),
        publisher_name=str(row.get("publisher_name") or ""),
        video_id=str(row.get("video_id") or ""),
        policy_scope=str(row.get("policy_scope") or "channel"),
        authorization_basis=str(row.get("authorization_basis") or "other_documented"),
        allowed_operations=tuple(row.get("allowed_operations") or ()),
        retention_policy=str(row.get("retention_policy") or "indefinite"),
        retention_until=row.get("retention_until"),
        reviewer=str(row.get("reviewer") or ""),
        reviewed_at=row.get("reviewed_at"),
        evidence_url=str(row.get("evidence_url") or ""),
        status=str(row.get("status") or "draft"),
        expires_at=row.get("expires_at"),
        notes=str(row.get("notes") or ""),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire one transcript with explicit permissions")
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--publisher-transcript-file", type=Path)
    parser.add_argument("--publisher-provenance", default="creator_provided_caption")
    parser.add_argument("--youtube-transcript-file", type=Path)
    parser.add_argument("--youtube-provenance", default="public_youtube_transcript_ui")
    parser.add_argument("--media-file", type=Path)
    parser.add_argument("--cohere-endpoint", default="")
    parser.add_argument("--cohere-enabled", action="store_true")
    parser.add_argument("--media-authorized", action="store_true")
    parser.add_argument("--processing-job-approved", action="store_true")
    parser.add_argument("--processing-service-approved", action="store_true")
    parser.add_argument("--policy-reference", default="")
    parser.add_argument("--stage-demo", action="store_true")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--report-out", type=Path)
    args = parser.parse_args()

    video = get_cached_video(args.video_id)
    publisher = None
    youtube = None
    if args.publisher_transcript_file:
        publisher = LocalTranscriptAdapter(
            args.publisher_transcript_file,
            method=AcquisitionMethod.PUBLISHER_TRANSCRIPT.value,
            provenance=args.publisher_provenance,
            source_url=str(video.get("original_url") or ""),
        )
    if args.youtube_transcript_file:
        youtube = LocalTranscriptAdapter(
            args.youtube_transcript_file,
            method=AcquisitionMethod.YOUTUBE_CAPTION.value,
            provenance=args.youtube_provenance,
            source_url=str(video.get("original_url") or ""),
        )

    cohere = None
    if args.media_file:
        if not args.cohere_endpoint:
            raise SystemExit("--media-file requires --cohere-endpoint; no endpoint is read from .env")
        from src.cohere_transcription_adapter import CohereTranscriptionAdapter

        adapter = CohereTranscriptionAdapter(args.cohere_endpoint, enabled=args.cohere_enabled)
        cohere = CohereMediaAdapter(
            adapter,
            args.media_file,
            job_approved=args.processing_job_approved,
            media_authorized=args.media_authorized,
            service_approved=args.processing_service_approved,
        )

    policy = _load_policy(args.policy_reference)
    outcome = acquire_video_transcript(
        video,
        publisher_adapter=publisher,
        youtube_adapter=youtube,
        cohere_adapter=cohere,
        policy=policy,
        allow_cohere=bool(cohere),
        media_available=bool(args.media_file),
        media_authorized=args.media_authorized,
        processing_job_approved=args.processing_job_approved,
        processing_service_approved=args.processing_service_approved,
        now=datetime.now(timezone.utc),
    )
    result: dict[str, Any] = {"video": video, "outcome": outcome.as_dict()}

    if outcome.validation:
        result["validation"] = outcome.validation
        if args.report_out:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(report_markdown(outcome.validation), encoding="utf-8")

    if args.stage_demo:
        if outcome.transcript is None:
            raise SystemExit(f"nothing to stage: {outcome.status.value} ({outcome.reason})")
        result["staged"] = stage_acquisition_outcome(outcome, video)

    payload = json.dumps(result, ensure_ascii=False, indent=2, default=str)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
